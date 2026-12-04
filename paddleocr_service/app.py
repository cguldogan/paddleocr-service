"""One local server: REST API (/health, /v1/parse) and an MCP endpoint (/mcp).

Both front ends share one Engine (one model, one MLX thread).
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import JSONResponse

from . import documents, postprocess
from .engine import PROMPTS, Engine

DEFAULT_MODEL = os.path.expanduser(
    "~/.local/share/paddleocr-service/models/PaddleOCR-VL-1.8-8bit"
)
RESULTS_DIR = Path(os.path.expanduser("~/.local/share/paddleocr-service/results"))
REST_MAX_PAGES = 200
MCP_MAX_PAGES = 30
MCP_INLINE_CHARS = 30_000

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
) -> dict:
    if task not in PROMPTS:
        raise ValueError(f"unknown task {task!r}; expected one of {sorted(PROMPTS)}")
    t0 = time.time()
    total, images = await asyncio.to_thread(
        documents.load_pages, data, name, pages, max_pages, crop
    )
    results = []
    for page_no, img in images:
        rec = await asyncio.wrap_future(engine.submit(img, task, max_tokens))
        out = postprocess.render(task, rec.raw, *img.size)
        results.append({
            "page": page_no,
            "width": img.size[0],
            "height": img.size[1],
            **out,
            "raw": rec.raw,
            "prompt_tokens": rec.prompt_tokens,
            "generated_tokens": rec.generated_tokens,
            "truncated": rec.truncated,
            "seconds": rec.seconds,
        })
    return {
        "file": name,
        "task": task,
        "total_pages": total,
        "pages": results,
        "seconds": round(time.time() - t0, 2),
    }


def to_markdown(result: dict) -> str:
    parts = []
    multi = result["total_pages"] > 1 or len(result["pages"]) > 1
    for p in result["pages"]:
        if multi:
            parts.append(f"<!-- page {p['page']} -->")
        parts.append(p["markdown"])
        warn = []
        if p["truncated"]:
            warn.append("output truncated at max_tokens")
        if p["stray_loc_tokens"]:
            warn.append("model emitted box tokens; they were removed")
        if warn:
            parts.append(f"<!-- page {p['page']}: {'; '.join(warn)} -->")
    return "\n\n".join(parts).strip() + "\n"


# ---- MCP -----------------------------------------------------------------------

mcp = MCPServer(
    name="paddleocr",
    instructions=(
        "Local document parser (PaddleOCR-VL-1.8 on Apple MLX). Use parse_document on an "
        "absolute path to a PDF or image. task='ocr' (default) returns the page text in "
        "reading order and works on whole pages. For a structured table, chart, formula "
        "or seal, pass crop=[x0,y0,x1,y1] (fractions of the page) around that element "
        "with the matching task. task='spotting' returns text lines with pixel boxes."
    ),
)


@mcp.tool()
async def parse_document(
    path: str,
    task: str = "ocr",
    pages: str | None = None,
    crop: list[float] | None = None,
    output_path: str | None = None,
    max_tokens: int = 4096,
) -> str:
    """Parse a PDF or image file with PaddleOCR-VL and return Markdown.

    Args:
        path: Absolute path to a PDF, PNG, JPEG, WebP, BMP, GIF or (multi-page) TIFF.
        task: ocr (page text, default) | table (Markdown table; crop to the table first
            for whole pages) | chart (chart to data table) | formula (LaTeX) |
            seal (stamp text) | spotting (each text line with its pixel box, JSON).
        pages: 1-based page selection such as "1-3,7". Default: all pages
            (at most 30 per call; split longer documents into ranges).
        crop: Optional [x0, y0, x1, y1] as fractions of the page (0-1), applied to
            every selected page, e.g. [0, 0.3, 1, 0.6] for the middle band.
        output_path: Optional absolute .md (or .json for spotting) path to also write
            the result to. Long results are always written to a file and summarised.
        max_tokens: Generation budget per page (default 4096).
    """
    try:
        data, name = await asyncio.to_thread(documents.read_path, path)
        result = await parse(data, name, task, pages, crop, max_tokens, MCP_MAX_PAGES)
    except (ValueError, FileNotFoundError, PermissionError) as e:
        raise ToolError(str(e)) from e
    if task == "spotting":
        body = json.dumps(
            [{"page": p["page"], "width": p["width"], "height": p["height"],
              "items": p["items"]} for p in result["pages"]],
            ensure_ascii=False, indent=1,
        )
    else:
        body = to_markdown(result)
    summary = (
        f"{name}: task={task}, pages {','.join(str(p['page']) for p in result['pages'])} "
        f"of {result['total_pages']}, {result['seconds']}s"
    )
    if any(p["truncated"] for p in result["pages"]):
        summary += " (some pages truncated; raise max_tokens)"
    if output_path is None and len(body) > MCP_INLINE_CHARS:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        ext = ".json" if task == "spotting" else ".md"
        output_path = str(RESULTS_DIR / f"{Path(name).stem}-{task}-{stamp}{ext}")
    if output_path:
        out = Path(output_path).expanduser()
        if not out.is_absolute():
            raise ToolError("output_path must be absolute")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(body, encoding="utf-8")
        summary += f"\nFull result written to {out} ({len(body)} chars)."
        if len(body) > MCP_INLINE_CHARS:
            return summary + "\n\nFirst part:\n\n" + body[:4000]
    return summary + "\n\n" + body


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
            args = {k: form.get(k) for k in ("task", "pages", "crop", "max_tokens", "format")}
        else:
            args = await request.json()
            if "path" not in args:
                return JSONResponse({"error": "send multipart 'file' or JSON 'path'"}, status_code=400)
            data, name = await asyncio.to_thread(documents.read_path, args["path"])
        crop = args.get("crop")
        if isinstance(crop, str) and crop.strip():
            crop = json.loads(crop)
        result = await parse(
            data, name,
            task=args.get("task") or "ocr",
            pages=args.get("pages") or None,
            crop=crop or None,
            max_tokens=int(args.get("max_tokens") or 4096),
        )
        if (args.get("format") or "json") == "markdown":
            return JSONResponse({"file": name, "markdown": to_markdown(result),
                                 "seconds": result["seconds"]})
        return JSONResponse(result)
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as e:
        return JSONResponse({"error": str(e)}, status_code=400)


app = mcp.streamable_http_app(streamable_http_path="/mcp", stateless_http=True)
