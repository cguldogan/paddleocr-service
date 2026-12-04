"""MCP smoke test against the running service: list tools, call parse_document.

    .venv/bin/python tests/mcp_smoke.py            # stdio proxy (what Claude Code uses)
    .venv/bin/python tests/mcp_smoke.py http://127.0.0.1:8090/mcp
"""

import asyncio
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

URL = sys.argv[1] if len(sys.argv) > 1 else "stdio"
SERVER = (
    StdioServerParameters(command=sys.executable, args=["-m", "paddleocr_service.mcp_stdio"])
    if URL == "stdio" else URL
)
FIX = Path(__file__).parent / "fixtures"


async def main():
    async with Client(SERVER, read_timeout_seconds=300) as client:
        tools = await client.list_tools()
        names = [t.name for t in tools.tools]
        print("tools:", names)
        assert "parse_document" in names
        r = await client.call_tool(
            "parse_document", {"path": str(FIX / "sample.pdf"), "pages": "1"}
        )
        text = r.content[0].text
        print(text[:600])
        assert not r.is_error, text
        assert "Harvest summary by crop" in text and "08814273" in text
        r = await client.call_tool(
            "parse_document",
            {"path": str(FIX / "sample.pdf"), "pages": "1", "task": "table",
             "crop": [0.05, 0.30, 0.95, 0.43]},
        )
        assert "| Winter wheat | 412 | 8.4 | 15.8 | 214 |" in r.content[0].text, r.content[0].text
        r = await client.call_tool("parse_document", {"path": "/nonexistent/x.pdf"})
        assert r.is_error and "no such file" in r.content[0].text, r.content[0].text
        print("error case:", r.content[0].text[:120])
        print("MCP OK")


asyncio.run(main())
