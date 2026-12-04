"""stdio MCP server for Claude Code (and other MCP clients that spawn servers).

Runs in the client's process tree, so it reads files with the client's macOS
privacy grants (Documents, Downloads, Desktop, iCloud...). It uploads the file
to the local service's /v1/parse and formats the result; the model stays in
the single launchd-managed service process.

    claude mcp add paddleocr -s user -- <venv>/bin/python -m paddleocr_service.mcp_stdio
"""

from __future__ import annotations

import json
import logging
import os

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from . import tooltext
from .documents import read_path

SERVICE = os.environ.get("PADDLEOCR_URL", "http://127.0.0.1:8090").rstrip("/")

mcp = MCPServer(name="paddleocr", instructions=tooltext.INSTRUCTIONS)
_client: httpx.AsyncClient | None = None


def _http_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=None))
    return _client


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
        data, name = read_path(path)
    except (ValueError, OSError) as e:
        raise ToolError(str(e)) from e
    form = {"task": task, "max_tokens": str(max_tokens), "max_pages": str(tooltext.MCP_MAX_PAGES)}
    if pages:
        form["pages"] = pages
    if review:
        form["review"] = "true"
    if fast_digital:
        form["fast_digital"] = "true"
    if crop:
        form["crop"] = json.dumps(crop)
    try:
        r = await _http_client().post(
            f"{SERVICE}/v1/parse", data=form, files={"file": (name, data)}
        )
    except httpx.HTTPError as e:
        raise ToolError(
            f"PaddleOCR service at {SERVICE} is not reachable ({e.__class__.__name__}). "
            "Start it with: launchctl kickstart -k gui/$(id -u)/com.cguldogan.paddleocr-service"
        ) from e
    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
    if r.status_code != 200:
        raise ToolError(body.get("error") or f"service returned HTTP {r.status_code}")
    try:
        return tooltext.format_tool_result(body, output_path)
    except (ValueError, OSError) as e:
        raise ToolError(str(e)) from e


def main():
    logging.getLogger("httpx").setLevel(logging.WARNING)
    mcp.run("stdio")


if __name__ == "__main__":
    main()
