# paddleocr-service

Local document parsing with PaddleOCR-VL-1.8 (8-bit MLX) on Apple Silicon.
One process on `127.0.0.1:8090` serves both:

- a REST API (`/health`, `/v1/parse`)
- an MCP server (`/mcp`, streamable HTTP, tool `parse_document`)

PDFs are rendered at 200 DPI. PNG, JPEG, WebP, BMP, GIF and multi-page TIFF are also accepted.
The model loads on the first request (about 0.5 s warm, ~15 s cold) and is unloaded after 15 minutes idle.

## Tasks

| task | output | use on |
|---|---|---|
| `ocr` (default) | page text in reading order; tables come out as aligned columns | whole pages |
| `table` | Markdown table (+ `rows`, raw `otsl`) | a table, so pass `crop` for whole pages |
| `chart` | data table | a chart (crop) |
| `formula` | LaTeX | a formula (crop) |
| `seal` | stamp text | a seal (crop) |
| `spotting` | each text line with a pixel `quad`/`bbox` | whole pages or crops |

`crop` is `[x0, y0, x1, y1]` as fractions of the page (0–1).
Only `spotting` uses the larger pixel budget. Giving other tasks a larger budget made full-page OCR worse in testing.

## REST

```sh
# upload
curl -s localhost:8090/v1/parse -F file=@report.pdf -F pages=1-3 -F format=markdown
# local file, table crop
curl -s localhost:8090/v1/parse -H 'content-type: application/json' \
  -d '{"path":"/abs/report.pdf","pages":"1","task":"table","crop":[0.05,0.30,0.95,0.43]}'
```

Fields: `task`, `pages` (`"1-3,7"`), `crop`, `max_tokens` (default 4096 per page), `format` (`json` | `markdown`).
The JSON response has one entry per page with `markdown`, `raw`, token counts, `truncated` and `stray_loc_tokens`.
Requests are processed one page at a time on a single MLX thread.

## MCP

Registered with Claude Code as a user-scoped server:

```sh
claude mcp add --transport http paddleocr http://127.0.0.1:8090/mcp -s user
```

`parse_document(path, task="ocr", pages=None, crop=None, output_path=None, max_tokens=4096)`.
It handles at most 30 pages per call. Results longer than 30k characters are written to
`~/.local/share/paddleocr-service/results/` and the tool returns the path plus a preview.

## Service

| | |
|---|---|
| LaunchAgent | `~/Library/LaunchAgents/com.cguldogan.paddleocr-service.plist`, generated from `launchd.plist.template` by `./install.sh` |
| Log | `~/Library/Logs/paddleocr-service/service.log` |
| Model | `~/.local/share/paddleocr-service/models/PaddleOCR-VL-1.8-8bit` (from `mlx-community/PaddleOCR-VL-1.8-8bit`) |
| Env | `PADDLEOCR_MODEL`, `PADDLEOCR_IDLE_UNLOAD` (s), `PADDLEOCR_JOB_TIMEOUT` (s) |

```sh
launchctl kickstart -k gui/$(id -u)/com.cguldogan.paddleocr-service   # restart
launchctl bootout gui/$(id -u)/com.cguldogan.paddleocr-service        # stop/uninstall
kill -USR1 <pid>   # dump all thread stacks to the log
```

If one job (model load or one page) runs longer than `PADDLEOCR_JOB_TIMEOUT`, the process dumps its stacks and exits, and launchd restarts it.

## Tests

```sh
arch -arm64 .venv/bin/python -m pytest -q tests/test_units.py      # no model needed
arch -arm64 .venv/bin/python tests/mcp_smoke.py                     # against the running service
```

The venv is arm64 (`arch -arm64`); the login shell runs under Rosetta.
