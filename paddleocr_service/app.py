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

from . import documents, postprocess, regions, tooltext, verify
from . import review as review_page
from .engine import DEFAULT_BATCH_SIZE, PROMPTS, Engine

MODELS_DIR = os.path.expanduser("~/.local/share/paddleocr-service/models")
DEFAULT_MODEL = os.path.join(MODELS_DIR, "PaddleOCR-VL-1.8-8bit")
DEFAULT_LAYOUT_MODEL = os.path.join(MODELS_DIR, "PP-DocLayoutV3-mlx")
REST_MAX_PAGES = 200
# Stop starting new pages after this many seconds; the rest is returned as next_pages.
# Keeps one MCP call well inside client timeouts (Oh My Pi: 900 s). 0 = no limit.
TIME_BUDGET = float(os.environ.get("PADDLEOCR_TIME_BUDGET", "600"))
USE_LAYOUT = os.environ.get("PADDLEOCR_LAYOUT", "1").lower() not in ("0", "false", "off")
FAST_DIGITAL = os.environ.get("PADDLEOCR_FAST_DIGITAL", "0").lower() in ("1", "true", "yes", "on")
PRELOAD = os.environ.get("PADDLEOCR_PRELOAD", "0").lower() in ("1", "true", "yes", "on")
BATCH_SIZE = max(1, int(os.environ.get("PADDLEOCR_BATCH_SIZE", str(DEFAULT_BATCH_SIZE))))
SELF_URL = os.environ.get("PADDLEOCR_URL", "http://127.0.0.1:8090").rstrip("/")
READ_TIMEOUT = 15  # s; a read blocked by macOS privacy protection never returns

engine = Engine(
    os.environ.get("PADDLEOCR_MODEL", DEFAULT_MODEL),
    idle_unload=float(os.environ.get("PADDLEOCR_IDLE_UNLOAD", "900")),
    job_timeout=float(os.environ.get("PADDLEOCR_JOB_TIMEOUT", "300")),
    layout_path=os.environ.get("PADDLEOCR_LAYOUT_MODEL", DEFAULT_LAYOUT_MODEL),
    batch_size=BATCH_SIZE,
    preload=PRELOAD,
)


async def _parse_page(
    pg: documents.Page,
    blocks: list[dict] | None,
    task: str,
    max_tokens: int,
    route: bool,
    layout_seconds: float,
    fast_digital: bool,
) -> dict:
    img = pg.image
    # Opt-in digital PDF fast path: plain-text pages with a PDF text layer skip the VLM.
    # Only when layout detection ran and found no table, figure, formula or seal: without
    # it a table would come back as loose text lines.
    if (
        fast_digital
        and task == "ocr"
        and pg.words is not None
        and route
        and regions.is_plain_text_blocks(blocks or [])
    ):
        td = time.monotonic()
        md = documents.words_to_markdown(pg.words, blocks)
        return {
            "markdown": md,
            "raw": md,
            "stray_loc_tokens": False,
            "prompt_tokens": 0,
            "generated_tokens": 0,
            "truncated": False,
            "looped": False,
            "retried": False,
            "seconds": round(layout_seconds + (time.monotonic() - td), 2),
            "source": "pdf_text_layer",
        }

    if blocks and regions.needs_routing(blocks):
        fields = await regions.read_page(
            engine, img, blocks, max_tokens, words=pg.words, fast_digital=fast_digital,
            scale_text=pg.dpi == documents.PDF_DPI,
        )
        fields["seconds"] = round(fields["seconds"] + layout_seconds, 2)
        return fields

    if route and not blocks and not regions.has_ink(img):
        return {
            "markdown": "",
            "raw": "",
            "stray_loc_tokens": False,
            "prompt_tokens": 0,
            "generated_tokens": 0,
            "truncated": False,
            "looped": False,
            "retried": False,
            "seconds": round(layout_seconds, 2),
        }

    sub_img, px_budget = img, None
    if task == "ocr" and blocks:
        cbox = regions.content_box(blocks, img.size, pg.words, img=img)
        if cbox is not None:
            sub_img = img.crop(tuple(cbox))
            if pg.dpi == documents.PDF_DPI:   # scans of unknown DPI keep the default
                px_budget = regions.text_pixel_budget(sub_img.size)

    rec = await asyncio.wrap_future(
        engine.submit(sub_img, task, max_tokens, max_pixels=px_budget)
    )
    return {
        **postprocess.render(task, rec.raw, *img.size),
        "raw": rec.raw,
        "prompt_tokens": rec.prompt_tokens,
        "generated_tokens": rec.generated_tokens,
        "truncated": rec.truncated,
        "looped": rec.looped,
        "retried": rec.retried,
        "seconds": round(rec.seconds + (layout_seconds if route else 0.0), 2),
    }


def _verify_chunk(
    chunk_pages: list[documents.Page], fields_list: list[dict], task: str
) -> list[dict | None]:
    """Check the OCR'd text against the PDF text layer.

    Text copied from the text layer (fast_digital) would match itself, so it is left out:
    a page taken wholly from it gets no check, and on a routed page only the OCR'd regions
    are compared, against the PDF words outside the copied blocks.
    """
    out: list[dict | None] = []
    for pg, fields in zip(chunk_pages, fields_list):
        check = fields.pop("_check", None)
        if task == "spotting" or pg.words is None or fields.get("source") == "pdf_text_layer":
            out.append(None)
        elif check:
            skip = set(check["skip_words"])
            words = [w for j, w in enumerate(pg.words) if j not in skip]
            out.append(verify.compare(check["markdown"], words))
        else:
            out.append(verify.compare(fields["markdown"], pg.words))
    return out


def _build_and_save_review(
    name: str, task: str, for_review: list[dict], seconds: float
):
    html = review_page.build(name, task, for_review, seconds)
    return review_page.save(name, html)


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
    layout: bool = True,
    time_budget: float = TIME_BUDGET,
    fast_digital: bool = FAST_DIGITAL,
) -> dict:
    if task not in PROMPTS:
        raise ValueError(f"unknown task {task!r}; expected one of {sorted(PROMPTS)}")
    t0 = time.time()
    src = await asyncio.to_thread(
        documents.DocumentSource, data, name, pages, max_pages, crop
    )
    try:
        total = src.total
        selected_count = len(src.selected)
        remaining = list(src.remaining)
        # Pages with tables/figures are read region by region (see regions.py).
        route = task == "ocr" and not crop and layout and USE_LAYOUT and engine.has_layout
        results, for_review = [], []
        chunk_size = engine.batch_size

        # Prefetch the first slice of pages, then pipeline CPU rendering with GPU execution.
        next_slice_task = (
            asyncio.create_task(asyncio.to_thread(src.load_slice, 0, chunk_size))
            if selected_count > 0
            else None
        )

        last_chunk, last_n = 0.0, 0
        for start in range(0, selected_count, chunk_size):
            # Pages run in chunks of batch_size: do not start a chunk that, at the pace of
            # the last one, would end past the budget (keeps an MCP call inside its timeout).
            # The prefetched slice is left to `finally`: a page we will not read must not
            # fail the call.
            n_next = min(chunk_size, selected_count - start)
            if (time_budget and results and last_n
                    and time.time() - t0 + last_chunk * n_next / last_n > time_budget):
                remaining = src.selected[start:] + remaining
                break

            tc = time.time()
            chunk_pages = await next_slice_task if next_slice_task is not None else []
            nxt_start = start + chunk_size
            next_slice_task = (
                asyncio.create_task(
                    asyncio.to_thread(src.load_slice, nxt_start, nxt_start + chunk_size)
                )
                if nxt_start < selected_count
                else None
            )

            blocks_list: list[list[dict] | None] = [None] * len(chunk_pages)
            tl_each = 0.0
            if route and chunk_pages:
                tl = time.time()
                blocks_list = await asyncio.wrap_future(
                    engine.submit_layout_batch([pg.image for pg in chunk_pages])
                )
                tl_each = (time.time() - tl) / len(chunk_pages)

            fields_list = await asyncio.gather(*(
                _parse_page(pg, blks, task, max_tokens, route, tl_each, fast_digital)
                for pg, blks in zip(chunk_pages, blocks_list)
            ))
            verifications = await asyncio.to_thread(
                _verify_chunk, chunk_pages, fields_list, task
            )

            spot_map: dict[int, object] = {}
            if review and task != "spotting":
                spot_idxs = [
                    idx for idx, (pg, fields) in enumerate(zip(chunk_pages, fields_list))
                    if pg.words is None
                    and (fields.get("generated_tokens", 0) > 0 or fields["markdown"].strip())
                ]
                if spot_idxs:
                    spot_recs = await asyncio.gather(*(
                        asyncio.wrap_future(
                            engine.submit(
                                chunk_pages[idx].image,
                                "spotting",
                                max(max_tokens, 4096),
                            )
                        )
                        for idx in spot_idxs
                    ))
                    spot_map = dict(zip(spot_idxs, spot_recs))

            for idx, (pg, fields, ver) in enumerate(
                zip(chunk_pages, fields_list, verifications)
            ):
                img = pg.image
                entry = {
                    "page": pg.number,
                    "width": img.size[0],
                    "height": img.size[1],
                    **fields,
                    "verification": ver,
                }
                results.append(entry)
                if review:
                    if task == "spotting":
                        lines = fields["items"]
                    elif pg.words is not None:
                        lines = documents.text_layer_lines(pg.words)
                    elif idx in spot_map:
                        lines = postprocess.spotting_items(spot_map[idx].raw, *img.size)
                    else:
                        lines = []
                    for_review.append({
                        **entry,
                        "image": img,
                        "lines": lines,
                        "lines_from_pdf": task != "spotting" and pg.words is not None,
                    })
            last_chunk, last_n = time.time() - tc, len(chunk_pages)
    finally:
        if next_slice_task is not None:
            await asyncio.gather(next_slice_task, return_exceptions=True)
        await asyncio.to_thread(src.close)

    result = {
        "file": name,
        "task": task,
        "total_pages": total,
        "pages": results,
        "seconds": round(time.time() - t0, 2),
    }
    if remaining:
        result["remaining_pages"] = documents.format_pages(remaining)
        result["next_pages"] = documents.format_pages(remaining[:selected_count])
        result["stopped_by"] = "time_budget" if len(results) < selected_count else "max_pages"
    if review:
        path = await asyncio.to_thread(
            _build_and_save_review, name, task, for_review, result["seconds"]
        )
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
    fast_digital: bool = False,
) -> str:
    try:
        data, name = await read_path(path)
        result = await parse(
            data, name, task, pages, crop, max_tokens, tooltext.MCP_MAX_PAGES,
            review=review, base_url=SELF_URL, fast_digital=fast_digital or FAST_DIGITAL,
        )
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
        "layout_model": engine.layout_path if engine.has_layout else None,
        "batch_size": engine.batch_size,
        "tasks": sorted(PROMPTS),
    })


def _flag(v, default: bool) -> bool:
    if v is None or v == "":
        return default
    return str(v).lower() in ("1", "true", "yes", "on")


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
                    ("task", "pages", "crop", "max_tokens", "max_pages", "format", "review",
                     "layout", "time_budget", "fast_digital")}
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
            review=_flag(args.get("review"), False),
            base_url=str(request.base_url).rstrip("/"),
            layout=_flag(args.get("layout"), True),
            time_budget=float(args["time_budget"]) if args.get("time_budget") not in (None, "")
            else TIME_BUDGET,
            fast_digital=_flag(args.get("fast_digital"), FAST_DIGITAL),
        )
        if (args.get("format") or "json") == "markdown":
            return JSONResponse({
                "file": name, "markdown": tooltext.to_markdown(result),
                "checks": tooltext.check_lines(result), "seconds": result["seconds"],
                **{k: result[k] for k in ("review_url", "review_path", "remaining_pages",
                                          "next_pages", "stopped_by") if k in result},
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
