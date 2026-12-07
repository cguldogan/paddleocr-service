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
Math the model writes as LaTeX is compared by its letters and numbers (`10^{6}` matches a PDF's `106`, `\log_{10}` matches `log10`, `0.001` matches `.001` but `5` does not match `0.5`). Numbers inside math always count, so a changed digit is always reported; on 44 text pages of a real report every one of 2,277 single-digit changes was flagged.

## Pages with tables and figures

Whole-page OCR on a page with a large table or chart often gets stuck repeating itself
("47 47 47…", `|---|---|…`) or skips the figure text. For `task=ocr` without `crop`, every page first
goes through a layout model (PP-DocLayoutV3, ~0.1 s per page). Pages with a table, chart or image are
read region by region:

- tables with the table prompt, as Markdown tables; tall tables in bands cut at blank rows, joined back into one table
- charts and images with the OCR prompt in smaller bands, marked `<!-- text read from a figure; may be incomplete -->`
- the text around them as one crop

A band that still loops is split in half once. Text-only pages stay a single whole-page call,
cropped to the detected blocks, the PDF words and the page's ink (so a stamp or margin note the
layout model misses is still read); a page whose ink reaches the edges, like a phone photo, is not cropped.
Each routed page has `regions` in the JSON result. Turn routing off per request with `layout=false`
(REST) or for the service with `PADDLEOCR_LAYOUT=0`.

Measured on a 92-page scientific report with a text layer (PDF words found by the OCR; all columns
scored with the same check, same code). Region bands are decoded in batches (`PADDLEOCR_BATCH_SIZE`,
default 4); batch 1 reads one band at a time:

| page | whole page | region by region, batch 1 | region by region, batch 4 (default) |
|---|---|---|---|
| 47 (dense table) | 359/365, 4.7 s (misread IDs) | 365/365, 4.9 s | 365/365, 4.9 s |
| 61 (large table) | 391/610, 16.9 s | 609/610, 11.7 s | 609/610, 7.1 s |
| 65 (heatmap) | 33/869, 17.3 s | 685/869, 12.2 s | 608/869, 9.6 s |
| 67 (large table) | 347/816, 16.2 s | 812/816, 15.6 s | 812/816, 11.0 s |
| 72 (large table) | 174/688, 16.5 s | 683/688, 13.5 s | 683/688, 9.8 s |
| 76 (large table) | 144/799, 4.5 s (looped) | 791/799, 15.6 s | 791/799, 11.3 s |
| 81 (large table) | 184/830, 4.5 s (looped) | 827/830, 18.8 s | 826/830, 13.3 s |
| 49 (charts) | 311/570, 3.1 s | 529/570, 5.1 s | 538/570, 4.8 s |
| 58 (figure with small labels) | 88/910, 2.0 s | 393/910, 7.0 s | 349/910, 7.2 s |
| 5 (text only) | 565/565, 4.1 s | one whole-page call (no table/figure) | same |

Batched decoding is not bit-identical to one band at a time. Where the model's first token is a near-tie
(on page 65 the top two first tokens scored the same) it can start on a different line of a figure and
stop there. At batch 4, pages 58 and 65 lose figure labels; batch 1 restores both. Set
`PADDLEOCR_BATCH_SIZE=1` for those numbers instead of the speed.

Figure text is still incomplete, and small heatmap values are often read without their decimal point
(`15` for `.15`); the check reports those. On the degraded scans in the error test (150 dpi scan, fax,
phone photo, 72 dpi, rotated photocopy) results were the same as whole-page reading within one word;
a table caption on the rotated photocopy was read twice.

**Repetition loops.** Generation stops as soon as a loop appears. A whole page is re-read once with a
mild repetition penalty; a region band is split in half instead. If it still loops, the text before the
loop is kept and the page is marked `looped`/INCOMPLETE. Crop to the element and use `task=table`/`chart`,
or read it visually.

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

Fields: `task`, `pages` (`"1-3,7"`), `crop`, `max_tokens` (default 4096 per page), `max_pages` (≤ 200), `format` (`json` | `markdown`), `review` (`true` for a review page), `fast_digital` (`true` to copy a digital PDF's own text layer for pages and blocks of plain text and run the VLM only on tables, figures, formulas and scans; needs the layout model; default `false`). Copied text is not checked against the text layer (it would match itself): such a page has `"source": "pdf_text_layer"` and no `verification`, and on a routed page the copied blocks carry that `source` in `regions` and only the OCR'd blocks are checked. A copied block takes the PDF words inside it (each word once, none inside a table or figure box) in the layout model's reading order, so side-by-side columns stay apart.
Unreadable or corrupt files return HTTP 400 with an `error` message.
The JSON response has one entry per page with `markdown`, `raw`, token counts, `truncated` and `stray_loc_tokens`.
Pages and region bands are batched (default batch size 4) on a single MLX thread; if a batch fails, its items are retried one by one so only the failing one reports an error.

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

`parse_document(path, task="ocr", pages=None, crop=None, output_path=None, max_tokens=4096, review=False, fast_digital=False)`.
It handles at most 30 pages per call. Results longer than 30k characters are written to
`~/.local/share/paddleocr-service/results/` and the tool returns the path plus a preview.
`output_path` must be an absolute `.md`, `.json` or `.txt` path.

## Service

| | |
|---|---|
| LaunchAgent | `~/Library/LaunchAgents/com.cguldogan.paddleocr-service.plist`, generated from `launchd.plist.template` by `./install.sh` |
| Log | `~/Library/Logs/paddleocr-service/service.log` |
| Model | `~/.local/share/paddleocr-service/models/PaddleOCR-VL-1.8-8bit` (from `mlx-community/PaddleOCR-VL-1.8-8bit`) |
| Layout model | `~/.local/share/paddleocr-service/models/PP-DocLayoutV3-mlx`, converted from `PaddlePaddle/PP-DocLayoutV3_safetensors` by `install.sh` (`python -m mlx_vlm.models.pp_doclayout_v3.convert`). Without it, pages are read whole. |
| Env | `PADDLEOCR_MODEL`, `PADDLEOCR_LAYOUT_MODEL`, `PADDLEOCR_LAYOUT` (0 = off), `PADDLEOCR_BATCH_SIZE` (default 4), `PADDLEOCR_FAST_DIGITAL` (1 = default `fast_digital=true`), `PADDLEOCR_PRELOAD` (1 = load models at startup), `PADDLEOCR_TIME_BUDGET` (s, default 600), `PADDLEOCR_IDLE_UNLOAD` (s, default 900; 0 = keep loaded), `PADDLEOCR_JOB_TIMEOUT` (s) |

One request stops starting new pages after `PADDLEOCR_TIME_BUDGET` seconds (REST: `time_budget`, 0 = no limit;
pages run in chunks of the batch size, and a chunk is not started if, at the pace of the last one, it would end
past the budget) and returns the rest as `remaining_pages`/`next_pages` with `stopped_by: "time_budget"`, so an MCP call stays
inside client timeouts.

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
