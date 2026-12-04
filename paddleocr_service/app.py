"""One local server: REST API (/health, /v1/parse) and an MCP endpoint (/mcp).

Both front ends share one Engine (one model, one MLX thread).
"""

from __future__ import annotations

import asyncio
import json
import os
import time

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse

from . import documents, postprocess, tooltext, verify
from . import review as review_page
from .engine import PROMPTS, Engine

DEFAULT_MODEL = os.path.expanduser(
    "~/.local/share/paddleocr-service/models/PaddleOCR-VL-1.8-8bit"
)
REST_MAX_PAGES = 200
SELF_URL = os.environ.get("PADDLEOCR_URL", "http://127.0.0.1:8090").rstrip("/")
READ_TIMEOUT = 15  # s; a read blocked by macOS privacy protection never returns

engine = Engine(
    os.environ.get("PADDLEOCR_MODEL", DEFAULT_MODEL),
    idle_unload=float(os.environ.get("PADDLEOCR_IDLE_UNLOAD", "900")),
    job_timeout=float(os.environ.get("PADDLEOCR_JOB_TIMEOUT", "300")),
)


async def parse(
    data: bytes,
    name: str,
    task: str = "ocr",
    pages: str | None = None,
    crop: list[float] | None = None,
    max_tokens: int = 4096,
    max_pages: int | None = REST_MAX_PAGES,
    review: bool = False,
    base_url: str = "",
) -> dict:
    if task not in PROMPTS:
        raise ValueError(f"unknown task {task!r}; expected one of {sorted(PROMPTS)}")
    t0 = time.time()
    total, loaded, remaining = await asyncio.to_thread(
        documents.load_pages, data, name, pages, max_pages, crop
    )
    results, for_review = [], []
    for pg in loaded:
        img = pg.image
        rec = await asyncio.wrap_future(engine.submit(img, task, max_tokens))
        out = postprocess.render(task, rec.raw, *img.size)
        entry = {
            "page": pg.number,
            "width": img.size[0],
            "height": img.size[1],
            **out,
            "raw": rec.raw,
            "prompt_tokens": rec.prompt_tokens,
            "generated_tokens": rec.generated_tokens,
            "truncated": rec.truncated,
            "looped": rec.looped,
            "retried": rec.retried,
            "seconds": rec.seconds,
            "verification": verify.compare(out["markdown"], pg.words)
            if pg.words is not None and task != "spotting" else None,
        }
        results.append(entry)
        if review:
            if task == "spotting":
                lines = out["items"]
            elif pg.words is not None:
                # the PDF's own text already gives line positions: skip the extra model pass
                lines = documents.text_layer_lines(pg.words)
            else:
                spot = await asyncio.wrap_future(engine.submit(img, "spotting", max(max_tokens, 4096)))
                lines = postprocess.spotting_items(spot.raw, *img.size)
            for_review.append({**entry, "image": img, "lines": lines,
                               "lines_from_pdf": task != "spotting" and pg.words is not None})
    result = {
        "file": name,
        "task": task,
        "total_pages": total,
        "pages": results,
        "seconds": round(time.time() - t0, 2),
    }
    if remaining:
        result["remaining_pages"] = documents.format_pages(remaining)
        result["next_pages"] = documents.format_pages(remaining[:len(loaded)])
    if review:
        html = review_page.build(name, task, for_review, result["seconds"])
        path = await asyncio.to_thread(review_page.save, name, html)
        result["review_path"] = str(path)
        result["review_url"] = f"{base_url}/review/{path.name}"
    return result


async def read_path(path: str) -> tuple[bytes, str]:
    try:
        return await asyncio.wait_for(asyncio.to_thread(documents.read_path, path), READ_TIMEOUT)
    except TimeoutError:
        raise documents.DocumentError(
            f"reading {path} timed out: macOS privacy protection is probably blocking the "
            "service from that folder. Use the stdio MCP server (paddleocr_service.mcp_stdio) "
            "or upload the file to /v1/parse as multipart; both read it in your own session."
        ) from None


# ---- MCP -----------------------------------------------------------------------

mcp = MCPServer(name="paddleocr", instructions=tooltext.INSTRUCTIONS)


@mcp.tool(description=tooltext.TOOL_DOC)
async def parse_document(
    path: str,
    task: str = "ocr",
    pages: str | None = None,
    crop: list[float] | None = None,
    output_path: str | None = None,
    max_tokens: int = 4096,
    review: bool = False,
) -> str:
    try:
        data, name = await read_path(path)
        result = await parse(data, name, task, pages, crop, max_tokens, tooltext.MCP_MAX_PAGES,
                             review=review, base_url=SELF_URL)
        return tooltext.format_tool_result(result, output_path)
    except (ValueError, OSError) as e:
        raise ToolError(str(e)) from e


# ---- REST ----------------------------------------------------------------------


@mcp.custom_route("/health", methods=["GET"])
async def health(request: Request) -> JSONResponse:
    return JSONResponse({
        "status": "ok",
        "model": engine.model_path,
        "model_loaded": engine.loaded,
        "tasks": sorted(PROMPTS),
    })


@mcp.custom_route("/v1/parse", methods=["POST"])
async def rest_parse(request: Request) -> JSONResponse:
    """multipart/form-data: file=<upload>, task, pages, crop (JSON list), max_tokens, format
    or application/json: {"path": "/abs/file.pdf", "task": ..., ...}

    format=json (default) returns per-page structure; format=markdown returns {"markdown": ...}.
    """
    try:
        ctype = request.headers.get("content-type", "")
        if ctype.startswith("multipart/form-data"):
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                return JSONResponse({"error": "missing 'file' upload"}, status_code=400)
            data, name = await upload.read(), upload.filename or "upload"
            args = {k: form.get(k) for k in
                    ("task", "pages", "crop", "max_tokens", "max_pages", "format", "review")}
        else:
            args = await request.json()
            if "path" not in args:
                return JSONResponse({"error": "send multipart 'file' or JSON 'path'"}, status_code=400)
            data, name = await read_path(args["path"])
        crop = args.get("crop")
        if isinstance(crop, str) and crop.strip():
            crop = json.loads(crop)
        result = await parse(
            data, name,
            task=args.get("task") or "ocr",
            pages=args.get("pages") or None,
            crop=crop or None,
            max_tokens=int(args.get("max_tokens") or 4096),
            max_pages=min(int(args.get("max_pages") or REST_MAX_PAGES), REST_MAX_PAGES),
            review=str(args.get("review") or "").lower() in ("1", "true", "yes", "on"),
            base_url=str(request.base_url).rstrip("/"),
        )
        if (args.get("format") or "json") == "markdown":
            return JSONResponse({
                "file": name, "markdown": tooltext.to_markdown(result),
                "checks": tooltext.check_lines(result), "seconds": result["seconds"],
                **{k: result[k] for k in ("review_url", "review_path", "remaining_pages",
                                          "next_pages") if k in result},
            })
        return JSONResponse(result)
    except (ValueError, OSError) as e:  # includes JSONDecodeError, DocumentError
        return JSONResponse({"error": str(e)}, status_code=400)


@mcp.custom_route("/review/{name}", methods=["GET"])
async def review_file(request: Request):
    name = request.path_params["name"]
    path = review_page.REVIEW_DIR / name
    if "/" in name or not name.endswith(".html") or not path.is_file():
        return PlainTextResponse("not found", status_code=404)
    return FileResponse(path, media_type="text/html")


app = mcp.streamable_http_app(streamable_http_path="/mcp", stateless_http=True)
