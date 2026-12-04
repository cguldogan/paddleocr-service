# paddleocr-service

Local document parsing with PaddleOCR-VL-1.8 (8-bit MLX) on Apple Silicon.
One process on `127.0.0.1:8090` serves both:

- a REST API (`/health`, `/v1/parse`)
- an MCP endpoint (`/mcp`, streamable HTTP, tool `parse_document`)

Claude Code uses a small stdio MCP proxy (`paddleocr_service.mcp_stdio`) instead of `/mcp`; see below.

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

## Checking the OCR

**Against the PDF's own text (automatic).** Many PDFs exported from software contain their text.
Every such page is compared with the OCR output, ignoring word order, with numbers counted separately.
Results appear in `verification` per page in JSON, `checks` in markdown format, and the first lines of the MCP result:

```
page 1: 139/141 words, 32/34 numbers match the PDF text — not in OCR: 8.4, 236; only in OCR: 8.1, 263
```

Scans and images have no such text; they say `no PDF text layer to check against (review visually)`.
If the PDF's text was itself made by another OCR tool, a difference means one of the two is wrong.
Lone letters are ignored, because separators like `|` are often read as `I`. Lone digits are not ignored.

**Repetition loops.** On chart and large-table pages the model can get stuck repeating itself
("47 47 47…", `|---|---|…`). Generation stops as soon as a loop appears, and the page is re-read once
with a mild repetition penalty. That recovered 2–4× more text on the test document's table pages.
If it loops again, the text before the loop is kept and the page is marked `looped`/INCOMPLETE.
For such pages, crop to the table or chart and use `task=table`/`chart`, or read them visually.

**Review page (`review=true`).** This builds a self-contained HTML page for each request and returns
`review_url` (served at `/review/<file>`) and `review_path` (under `~/.local/share/paddleocr-service/results/reviews/`,
kept 30 days).
For PDFs with their own text, line boxes come from that text, at no extra cost, and the red marks show the OCR differences.
For scans and images, a second model pass (`spotting`) finds the line boxes and enables **Text on page**.

- The scan, with a box around every recognized line. Click a box to see what was read there.
- **Text on page** (key `T`) draws the recognized text over the scan at the same place. Flip it on and off to spot misreads.
- **Differences**: words in the PDF text that the OCR missed are red boxes on the scan, and OCR words not in the PDF are red in the text.

`tests/fixtures/tampered_report.pdf` shows this. Its text layer says 8.4 and 236, but the page shows 8.1 and 263.

## REST

```sh
# upload
curl -s localhost:8090/v1/parse -F file=@report.pdf -F pages=1-3 -F format=markdown
# local file, table crop
curl -s localhost:8090/v1/parse -H 'content-type: application/json' \
  -d '{"path":"/abs/report.pdf","pages":"1","task":"table","crop":[0.05,0.30,0.95,0.43]}'
```

Fields: `task`, `pages` (`"1-3,7"`), `crop`, `max_tokens` (default 4096 per page), `max_pages` (≤ 200), `format` (`json` | `markdown`), `review` (`true` for a review page).
Unreadable or corrupt files return HTTP 400 with an `error` message.
The JSON response has one entry per page with `markdown`, `raw`, token counts, `truncated` and `stray_loc_tokens`.
Requests are processed one page at a time on a single MLX thread.

## MCP

Registered with Claude Code as a user-scoped **stdio** server:

```sh
claude mcp add paddleocr -s user -- /usr/bin/arch -arm64 \
  ~/src/paddleocr-service/.venv/bin/python -m paddleocr_service.mcp_stdio
```

Why stdio: macOS privacy protection (TCC) blocks the launchd process from `~/Documents`,
`~/Downloads`, `~/Desktop` and similar folders, and its reads there just block.
The stdio proxy runs under Claude Code, so it reads files with your terminal's access and
uploads them to `/v1/parse`. The model still runs only in the launchd service.
The HTTP `/mcp` endpoint and `/v1/parse` with a JSON `path` read files in the service itself.
They work for unprotected locations such as `~/src` or external volumes.
For protected folders they give up after 15 s with an explanatory error.
Multipart upload works from anywhere.

Oh My Pi uses the same proxy, configured in `~/.omp/agent/mcp.json`:

```json
{"mcpServers": {"paddleocr": {"type": "stdio", "command": "/usr/bin/arch",
  "args": ["-arm64", "<project>/.venv/bin/python", "-m", "paddleocr_service.mcp_stdio"],
  "timeout": 900000}}}
```

`parse_document(path, task="ocr", pages=None, crop=None, output_path=None, max_tokens=4096, review=False)`.
It handles at most 30 pages per call. Results longer than 30k characters are written to
`~/.local/share/paddleocr-service/results/` and the tool returns the path plus a preview.
`output_path` must be an absolute `.md`, `.json` or `.txt` path.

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
arch -arm64 .venv/bin/python tests/mcp_smoke.py                     # stdio proxy -> running service
arch -arm64 .venv/bin/python tests/mcp_smoke.py http://127.0.0.1:8090/mcp
```

The venv is arm64 (`arch -arm64`); the login shell runs under Rosetta.

## Test fixtures

- `a4_report.png`, `digital_report.pdf`, `tampered_report.pdf` and the report pages in `sample.pdf` were generated for this project (fictional farm and company data).
- `paddle_general_ocr_001.png` and `paddle_table_recognition.jpg` (also page 3 of `sample.pdf`) come from Hugging Face's
  [`hf-internal-testing/transformers-synthetic-assets`](https://huggingface.co/datasets/hf-internal-testing/transformers-synthetic-assets) (CC0-1.0).

## License

Apache-2.0, see [LICENSE](LICENSE). The PaddleOCR-VL-1.8 model weights are not part of this repository; they have their own license (Apache-2.0, from PaddlePaddle).
