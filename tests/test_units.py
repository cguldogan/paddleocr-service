from pathlib import Path

import pytest

from paddleocr_service import documents, postprocess, tooltext, verify

FIX = Path(__file__).parent / "fixtures"


def test_parse_pages():
    assert documents.parse_pages(None, 3) == [1, 2, 3]
    assert documents.parse_pages("2-", 4) == [2, 3, 4]
    assert documents.parse_pages("1,3-4,3", 5) == [1, 3, 4]
    assert documents.parse_pages("2-9", 3) == [2, 3]
    with pytest.raises(ValueError):
        documents.parse_pages("9", 3)
    with pytest.raises(ValueError):
        documents.parse_pages("3-1", 3)


def test_pdf_pages_and_crop():
    data = (FIX / "sample.pdf").read_bytes()
    total, pages, _ = documents.load_pages(data, "sample.pdf", "1,3")
    assert total == 3 and [p.number for p in pages] == [1, 3]
    assert pages[0].words is None  # image-only PDF: no text layer
    _, [full], _ = documents.load_pages(data, "sample.pdf", "1")
    _, [half], _ = documents.load_pages(data, "sample.pdf", "1", crop=[0, 0, 0.5, 1])
    full, half = full.image, half.image
    assert abs(half.size[0] - full.size[0] / 2) <= 1 and half.size[1] == full.size[1]
    _, first, rest = documents.load_pages(data, "sample.pdf", None, max_pages=2)
    assert [p.number for p in first] == [1, 2] and rest == [3]
    assert documents.format_pages([1, 2, 3, 5, 7, 8]) == "1-3,5,7-8"


def test_read_path_rejects_relative_and_unknown(tmp_path):
    with pytest.raises(ValueError):
        documents.read_path("relative.pdf")
    bad = tmp_path / "x.docx"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError):
        documents.read_path(str(bad))


def test_otsl_to_markdown_with_merges():
    otsl = "<fcel>A<fcel>B<lcel><nl><fcel>1<ecel><fcel>3<nl><ucel><fcel>x|y<fcel>z<nl>"
    rows = postprocess.otsl_to_rows(otsl)
    assert rows == [["A", "B", ""], ["1", "", "3"], ["", "x|y", "z"]]
    md = postprocess.rows_to_markdown(rows)
    assert md.splitlines()[1] == "|---|---|---|"
    assert "x\\|y" in md


def test_spotting_items_scale_to_pixels():
    raw = "Title<|LOC_100|><|LOC_200|><|LOC_500|><|LOC_200|><|LOC_500|><|LOC_300|><|LOC_100|><|LOC_300|>"
    [item] = postprocess.spotting_items(raw, 1000, 2000)
    assert item["text"] == "Title"
    assert item["bbox"] == [100.0, 400.0, 500.0, 600.0]


def test_render_strips_stray_loc_in_ocr():
    out = postprocess.render("ocr", "Hello<|LOC_1|><|LOC_2|>", 10, 10)
    assert out["markdown"] == "Hello" and out["stray_loc_tokens"]


def test_chart_rows():
    out = postprocess.render("chart", "Year | Sales\n2020 | 5\n2021 | 7", 10, 10)
    assert out["rows"] == [["Year", "Sales"], ["2020", "5"], ["2021", "7"]]
    assert out["markdown"].startswith("| Year | Sales |")


def test_corrupt_files_raise_document_error():
    with pytest.raises(documents.DocumentError):
        documents.load_pages(b"%PDF-1.7 garbage", "bad.pdf")
    with pytest.raises(documents.DocumentError):
        documents.load_pages(b"not an image", "bad.png")


def test_verify_bag_of_words_and_numbers():
    words = [("Winter", [0, 0, 1, 1]), ("wheat", [1, 0, 2, 1]), ("412", [2, 0, 3, 1]),
             ("8.4", [3, 0, 4, 1]), ("(EUR/t)", [4, 0, 5, 1])]
    # order differs, punctuation differs: still a match
    v = verify.compare("EUR/t: wheat WINTER 412 8.4", words)
    assert v["status"] == "match" and v["numbers_matched"] == v["numbers_total"] == 2
    v = verify.compare("Winter wheat 412 8.1 EUR/t", words)
    assert v["status"] == "differences"
    assert [m["text"] for m in v["missing"]] == ["8.4"] and v["missing"][0]["box"] == [3, 0, 4, 1]
    text = "Winter wheat 412 8.1 EUR/t"
    [x] = v["extra"]
    assert text[x["span"][0]:x["span"][1]] == "8.1"
    assert v["numbers_matched"] == 1 and v["numbers_total"] == 2
    assert "not in OCR: 8.4" in verify.summary_line(1, v)
    # a separator read as "I" is ignored, a lone digit is not
    assert verify.compare("Winter wheat I 412 8.4 EUR/t", words)["status"] == "match"
    assert verify.compare("Winter wheat 7 412 8.4 EUR/t", words)["status"] == "differences"


def test_digital_pdf_text_layer_words():
    data = (FIX / "digital_report.pdf").read_bytes()
    _, [pg], _ = documents.load_pages(data, "digital_report.pdf", "1")
    toks = [w for w, _ in pg.words]
    assert "NRF-HV-2026-114" in toks and "412" in toks
    w, h = pg.image.size
    assert all(0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h for _, b in pg.words)
    _, [top], _ = documents.load_pages(data, "digital_report.pdf", "1", crop=[0, 0, 1, 0.2])
    assert top.words and len(top.words) < len(pg.words)


def test_verify_ignores_split_differences_and_latex():
    W = lambda *ws: [(w, [0, 0, 1, 1]) for w in ws]
    # superscript affiliation, line-break hyphenation, compound, list, LaTeX delta
    words = W("Zhou2,a", "ex-", "perimental", "large", "scale", "20,", "100", "∆", "gain", "8.4",
              "xctrl", "1Google", "84")
    v = verify.compare("Zhou 2,a experimental large-scale 20,100 $\\Delta$ gain 8.4 x_{\\mathrm{ctrl}} 1 Google 84", words)
    assert v["status"] == "match", v
    v = verify.compare("Zhou 2,a experimental large-scale 20,100 $\\Delta$ gain 8.1 x_{\\mathrm{ctrl}} 1 Google 8", words)
    assert [m["text"] for m in v["missing"]] == ["8.4", "84"] and [x["text"] for x in v["extra"]] == ["8.1", "8"]
    # most PDF words absent: a figure page, not a word list
    v = verify.compare("Figure 3", W(*[f"label{i}" for i in range(40)], "Figure", "3"))
    assert v["status"] == "low_match" and "LOW" in verify.summary_line(3, v)


def test_verify_keeps_plain_underscores():
    v = verify.compare("cell line CVCL_0399", [(w, [0, 0, 1, 1]) for w in ("cell", "line", "CVCL_0399")])
    assert v["status"] == "match", v



def test_verify_math_and_number_normalization():
    W = lambda *ws: [(w, [0, 0, 1, 1]) for w in ws]
    # \( \) math, \log, Greek, powers of ten, percent, leading zero, colon, apostrophes
    words = W("We", "set", "sm", "=", "log10", "δx", "106", "cells", "at", "5%", "p", "<", ".001",
              "doi:10.1016/j.cell", "Cameron1", "cell’s")
    text = ("We set \\(s_{m}\\) = \\log_{10} \\(\\delta x\\) \\(10^{6}\\) cells at \\(5\\%\\) "
            "p < 0.001 doi:10.1016/j.cell Cameron\\(^{1}\\) cell's")
    v = verify.compare(text, words)
    assert v["status"] == "match", v
    # a wrong digit anywhere still counts: exponent, superscript, leading-zero number, percent
    for bad, want in (("10^{7}", "106"), ("Cameron\\(^{4}\\)", "cameron1"),
                      ("0.002", ".001"), ("\\(6\\%\\)", "5%")):
        good = {"106": "10^{6}", "cameron1": "Cameron\\(^{1}\\)", ".001": "0.001", "5%": "\\(5\\%\\)"}[want]
        v = verify.compare(text.replace(good, bad), words)
        assert v["status"] != "match", (bad, v)
        assert v["numbers_matched"] < v["numbers_total"], (bad, v)
    # a dropped "0." is a difference, not a leading-zero variant
    assert verify.compare("5", [("0.5", [0, 0, 1, 1])])["status"] != "match"
    assert verify.compare("0.5", [(".5", [0, 0, 1, 1])])["status"] == "match"
    assert verify.compare(".5", [("0.5", [0, 0, 1, 1])])["status"] == "match"
    # spans of extra tokens point into the original text, also inside math
    t2 = text.replace("10^{6}", "10^{7}")
    assert {t2[x["span"][0]:x["span"][1]] for x in verify.compare(t2, words)["extra"]} >= {"7"}


def test_find_loop():
    from paddleocr_service.engine import find_loop
    ok = "Normal text. " * 3 + "| a | b |\n|---|---|\n| 1 | 2 |\n"
    assert find_loop(ok) is None
    txt = "Header line\n" + "47 " * 400
    at = find_loop(txt)
    assert at is not None and txt[:at].startswith("Header line") and len(txt[:at]) < 20
    assert find_loop("intro " + "|---" * 300) is not None
    assert find_loop("x" + "Unseen pert./cell\n" * 40) is not None


def test_text_layer_lines():
    words = [("Hello", [10, 10, 50, 20]), ("world", [55, 10, 100, 20]), ("Next", [10, 30, 40, 40])]
    lines = documents.text_layer_lines(words)
    assert [l["text"] for l in lines] == ["Hello world", "Next"]
    assert lines[0]["bbox"] == [10, 10, 100, 20]



def test_regions_plan_groups_text_but_not_across_tables():
    from paddleocr_service import regions
    B = lambda label, box: {"label": label, "box": box}
    blocks = [B("doc_title", [100, 50, 900, 100]), B("text", [100, 120, 900, 300]),
              B("table", [100, 320, 900, 800]), B("text", [100, 820, 900, 900]),
              B("formula", [120, 830, 300, 850]),          # inline, inside the text block
              B("footer", [100, 950, 900, 980])]
    plan = regions.plan(blocks)
    assert [r.kind for r in plan] == ["text", "table", "text"]
    assert plan[0].box == [100, 50, 900, 300] and plan[2].box == [100, 820, 900, 980]
    # two columns: right column starts at the top, but merging would cover the figure
    blocks = [B("text", [50, 100, 450, 900]), B("chart", [500, 500, 950, 900]),
              B("text", [500, 100, 950, 480])]
    assert [r.kind for r in regions.plan(blocks)] == ["text", "figure", "text"]
    assert not regions.needs_routing([B("text", [0, 0, 1, 1]), B("header", [0, 0, 1, 1])])
    assert regions.needs_routing([B("text", [0, 0, 1, 1]), B("image", [0, 0, 1, 1])])


def test_regions_bands_cut_at_blank_rows():
    from PIL import Image, ImageDraw
    from paddleocr_service import regions
    img = Image.new("RGB", (1000, 3000), "white")
    d = ImageDraw.Draw(img)
    for y in range(0, 3000, 50):          # a text line every 50 px, blank rows between
        d.rectangle([20, y + 10, 980, y + 30], fill="black")
    bands = regions.bands(img, 1_000_000)
    assert bands[0][0] == 0 and bands[-1][1] == 3000
    assert all(b - a <= 1000 + regions.MIN_BAND for a, b in bands)
    ink = __import__("numpy").asarray(img.convert("L")) < 200
    assert all(not ink[a].any() for a, _ in bands[1:])  # every cut lies in a blank row
    assert regions.bands(img.crop((0, 0, 1000, 800)), 1_000_000) == [(0, 800)]
    # no sliver at the bottom: a short remainder joins the band above
    assert all(b - a >= regions.MIN_BAND for a, b in regions.bands(img.crop((0, 0, 1000, 1030)), 1_000_000))


def test_regions_table_bands_join_into_one_table():
    from types import SimpleNamespace as NS
    from paddleocr_service import regions
    rec = lambda raw: NS(raw=raw)
    p1 = regions.Piece("table", rec("<fcel>Gene<fcel>Value<nl><fcel>A<fcel>1<nl>"), (100, 100))
    p2 = regions.Piece("table", rec("<fcel>B<fcel>2<nl><fcel>C<fcel>3<nl>"), (100, 100))
    md = regions._region_markdown("table", [p1, p2])
    seps = lambda m: sum(l.startswith("|---") for l in m.splitlines())
    assert seps(md) == 1 and md.splitlines()[-1] == "| C | 3 |"
    # different column counts: kept as separate tables
    p3 = regions.Piece("table", rec("<fcel>x<fcel>y<fcel>z<nl>"), (100, 100))
    assert seps(regions._region_markdown("table", [p1, p3])) == 2
    fig = regions._region_markdown("figure", [regions.Piece("ocr", rec("Axis 1"), (10, 10))])
    assert fig.startswith(regions.FIGURE_NOTE)
    # the figure note is not counted as OCR text by the check
    v = verify.compare(fig, [("Axis", [0, 0, 1, 1]), ("1", [0, 0, 1, 1])])
    assert v["status"] == "match", v


def test_find_loop_spotting_drifting_loc_and_long_periods():
    from paddleocr_service.engine import find_loop

    # Distinct spotting lines with 8 LOC tokens each must NOT trigger a loop
    distinct = "\n".join(
        f"Row {i} text<|LOC_100|><|LOC_{100 + i * 20}|><|LOC_500|><|LOC_{100 + i * 20}|>"
        f"<|LOC_500|><|LOC_{115 + i * 20}|><|LOC_100|><|LOC_{115 + i * 20}|>"
        for i in range(12)
    )
    assert find_loop(distinct) is None

    # Drifting coordinates (crossing 2-digit -> 3-digit LOC numbers) on a repeated line MUST trigger
    head = "Title<|LOC_80|><|LOC_50|><|LOC_400|><|LOC_50|><|LOC_400|><|LOC_70|><|LOC_80|><|LOC_70|>\n"
    drifting = "\n".join(
        f"Stuck label<|LOC_98|><|LOC_{95 + i}|><|LOC_300|><|LOC_{95 + i}|>"
        f"<|LOC_300|><|LOC_{110 + i}|><|LOC_98|><|LOC_{110 + i}|>"
        for i in range(8)
    )
    at = find_loop(head + drifting)
    assert at is not None
    kept = (head + drifting)[:at]
    assert kept.startswith("Title") and kept.count("Stuck label") == 1
    assert "<|LOC_" not in kept.split("Stuck label")[1] or kept.rstrip().endswith("|>")

    # Long (>160 char) repeated row is caught, while space-aligned columns do not false-positive
    long_row = "| " + " | ".join(f"col_{j:02d}_value" for j in range(16)) + " |\n"
    assert len(long_row) > 200
    assert find_loop("Intro\n" + long_row * 7) is not None
    assert find_loop("ColA" + " " * 90 + "ColB\nNext line") is None
    assert find_loop("prefix " + "0" * 45) is not None


def test_document_source_slices_and_words_to_markdown():
    data = (FIX / "sample.pdf").read_bytes()
    with documents.DocumentSource(data, "sample.pdf", None, max_pages=2) as src:
        assert src.total == 3 and src.selected == [1, 2] and src.remaining == [3]
        p1 = src.load_slice(0, 1)
        p2 = src.load_slice(1, 2)
        assert [p.number for p in p1] == [1] and [p.number for p in p2] == [2]

    ddata = (FIX / "digital_report.pdf").read_bytes()
    _, [pg], _ = documents.load_pages(ddata, "digital_report.pdf", "1")
    blocks = [
        {"label": "doc_title", "box": [0, 0, pg.image.width, 220]},
        {"label": "text", "box": [0, 220, pg.image.width, pg.image.height]},
    ]
    md = documents.words_to_markdown(pg.words, blocks)
    assert md.startswith("# ")
    assert verify.compare(md, pg.words)["status"] == "match"


def test_content_box_and_text_pixel_budget():
    from paddleocr_service import regions

    # Half-filled page crops to content + words without losing any word
    blocks = [{"label": "text", "box": [150, 100, 1450, 950]}]
    words = [("FooterNote", [160.0, 1050.0, 320.0, 1080.0])]
    cbox = regions.content_box(blocks, (1653, 2339), words)
    assert cbox is not None and cbox[3] >= 1080
    # Almost-full page returns None to skip redundant crop
    full_blocks = [{"label": "text", "box": [20, 20, 1630, 2310]}]
    assert regions.content_box(full_blocks, (1653, 2339)) is None
    # Quarter-page crop gets proportional budget < MAX_PIXELS, full page clamps to MAX_PIXELS
    q = regions.text_pixel_budget((1400, 500))
    assert regions.MIN_PIXELS <= q < regions.MAX_PIXELS
    assert regions.text_pixel_budget((1653, 2339)) == regions.MAX_PIXELS


class _FakeEngine:
    """Stands in for the MLX engine: fixed layout blocks, canned recognitions."""

    def __init__(self, blocks, text="OCR TEXT"):
        self.blocks, self.text, self.calls = blocks, text, []
        self.has_layout, self.batch_size = True, 4

    def _done(self, value):
        from concurrent.futures import Future

        f = Future()
        f.set_result(value)
        return f

    def submit_layout_batch(self, images):
        return self._done([self.blocks for _ in images])

    def submit(self, image, task, max_tokens, retry=True, max_pixels=None):
        from paddleocr_service.engine import Recognition

        self.calls.append(task)
        # a tall region is read in several bands: the text comes back once
        text = self.text if len(self.calls) == 1 else ""
        return self._done(Recognition(text, 10, 5, False, 0.1))


def _fast_parse(monkeypatch, blocks, layout=True, text="OCR TEXT"):
    import asyncio
    from paddleocr_service import app

    fake = _FakeEngine(blocks, text)
    monkeypatch.setattr(app, "engine", fake)
    data = (FIX / "digital_report.pdf").read_bytes()
    res = asyncio.run(app.parse(data, "digital_report.pdf", layout=layout, fast_digital=True))
    return res, fake


def test_fast_digital_plain_page_is_copied_and_not_self_checked(monkeypatch):
    blocks = [{"label": "doc_title", "box": [0, 0, 1700, 220]},
              {"label": "text", "box": [0, 220, 1700, 2200]}]
    res, fake = _fast_parse(monkeypatch, blocks)
    [pg] = res["pages"]
    assert pg["source"] == "pdf_text_layer" and fake.calls == []
    assert pg["markdown"].startswith("# ")
    # copied text would match itself: no check, and the summary says so
    assert pg["verification"] is None
    [line] = tooltext.check_lines(res)
    assert "copied from the PDF's own text layer" in line
    from paddleocr_service import review

    from PIL import Image

    html = review._page_html({**pg, "image": Image.new("RGB", (8, 8), "white"), "lines": []})
    assert "copied from the PDF text layer" in html and "no PDF text" not in html
    assert "nothing was OCR'd" in html and "where the OCR differs" not in html


def test_fast_digital_needs_layout(monkeypatch):
    # without layout detection a table could not be told apart: OCR the page
    res, fake = _fast_parse(monkeypatch, [], layout=False)
    [pg] = res["pages"]
    assert "source" not in pg and fake.calls == ["ocr"]
    assert pg["verification"] is not None


def test_fast_digital_routed_page_checks_only_ocr_regions(monkeypatch):
    data = (FIX / "digital_report.pdf").read_bytes()
    _, [ref], _ = documents.load_pages(data, "digital_report.pdf", "1")
    w, h = ref.image.size
    blocks = [{"label": "text", "box": [0, 0, w, h // 2]},
              {"label": "table", "box": [0, h // 2 + 30, w, h]}]
    # the copied block takes the words whose center is in its box, with 2 px slack
    lower = [t for t, b in ref.words if (b[1] + b[3]) / 2 > h // 2 + 2]
    res, fake = _fast_parse(monkeypatch, blocks, text=" ".join(lower))
    [pg] = res["pages"]
    assert "source" not in pg and fake.calls and set(fake.calls) == {"table"}
    assert [g.get("source") for g in pg["regions"]] == ["pdf_text_layer", None]
    v = pg["verification"]
    # only the table's words are checked: the copied upper half is left out
    assert v["words_total"] < len(ref.words) and v["status"] == "match", v
    assert "not checked" in tooltext.check_lines(res)[0]
    # spans of the check index the page markdown (the review page marks them there)
    res, _ = _fast_parse(monkeypatch, blocks, text=" ".join(lower) + " Bogusword")
    [pg] = res["pages"]
    [x] = pg["verification"]["extra"]
    assert pg["markdown"][x["span"][0]:x["span"][1]] == "Bogusword"


def test_time_budget_stops_between_chunks(monkeypatch):
    import asyncio
    from paddleocr_service import app

    fake = _FakeEngine([])
    fake.batch_size = 1
    monkeypatch.setattr(app, "engine", fake)
    data = (FIX / "sample.pdf").read_bytes()
    res = asyncio.run(app.parse(data, "sample.pdf", layout=False, time_budget=1e-6))
    assert [p["page"] for p in res["pages"]] == [1]
    assert res["stopped_by"] == "time_budget" and res["next_pages"] == "2-3"
    res = asyncio.run(app.parse(data, "sample.pdf", layout=False, time_budget=0))
    assert len(res["pages"]) == 3 and "stopped_by" not in res


def test_text_layer_word_boxes_hold_their_words():
    # word boxes must come from the same character index as the text (pdfium's bulk
    # text does not line up with get_charbox; that put 26k words of a report in wrong places)
    import pypdfium2 as pdfium

    for name in ("digital_report.pdf", "tampered_report.pdf"):
        doc = pdfium.PdfDocument((FIX / name).read_bytes())
        s = documents.PDF_DPI / 72
        for page in doc:
            tp, h = page.get_textpage(), page.get_height()
            for word, (x0, y0, x1, y1) in documents._text_layer_words(page, s) or []:
                inside = tp.get_text_bounded(x0 / s - 1, h - y1 / s - 1, x1 / s + 1, h - y0 / s + 1)
                assert word in inside.replace("\r", "").replace("\n", ""), (name, word)


def test_text_layer_empty_characters_keep_index_alignment():
    # pdfium reports some generated characters as empty strings; they break words, and
    # every later character keeps its own index for get_charbox (the bulk text does not)
    chars = list("Totals (") + [""] + list("=) 42 apples and pears")

    class TP:
        def count_chars(self): return len(chars)
        def get_text_range(self, i, n): return chars[i]
        def get_text_bounded(self, *a): return "".join(chars)
        def get_charbox(self, i): return (10.0 * i, 0.0, 10.0 * i + 8, 10.0)
        def close(self): pass

    class P:
        def get_textpage(self): return TP()
        def get_height(self): return 10.0

    words = documents._text_layer_words(P(), 1.0)
    assert [w for w, _ in words] == ["Totals", "(", "=)", "42", "apples", "and", "pears"]
    starts, prev = [], ""
    for i, c in enumerate(chars):   # index of each word's first character
        if c.strip() and not prev.strip():
            starts.append(i)
        prev = c
    assert [box[0] for _, box in words] == [10.0 * i for i in starts]


def test_find_loop_leaves_repetitive_content_alone():
    from paddleocr_service.engine import find_loop

    def spot(text, n, step):
        return "".join(
            f"{text}<|LOC_100|><|LOC_{100 + i * step}|><|LOC_150|><|LOC_{100 + i * step}|>"
            f"<|LOC_150|><|LOC_{120 + i * step}|><|LOC_100|><|LOC_{120 + i * step}|>\n"
            for i in range(n))

    for content in ("Contents\n1 Introduction " + "." * 60,   # dot leaders
                    "Name: " + "_" * 45, "Section\n" + "-" * 50,
                    "|" + "---|" * 41,                        # wide table separator
                    "| a | b |\n" + "| n/a | n/a | n/a | n/a | n/a | n/a | n/a |\n" * 6,
                    "| " + "0 | " * 45,                       # a row of zero cells
                    spot("Yes", 8, 30)):                      # same word down a column
        assert find_loop(content) is None, content[:40]
    assert find_loop("Title\n" + spot("Stuck", 8, 0)) is not None   # exact repeat
    assert find_loop("Title\n" + spot("Stuck", 8, 1)) is not None   # creeping boxes


def _spot_line(text, y):
    return (f"{text}<|LOC_100|><|LOC_{y}|><|LOC_300|><|LOC_{y}|>"
            f"<|LOC_300|><|LOC_{y + 20}|><|LOC_100|><|LOC_{y + 20}|>")


def test_find_loop_spotting_after_real_identical_cells():
    from paddleocr_service.engine import _TAIL_WINDOW, find_loop

    head = "Header<|LOC_10|><|LOC_10|><|LOC_90|><|LOC_10|><|LOC_90|><|LOC_30|><|LOC_10|><|LOC_30|>\n"
    real = [_spot_line("Yes", y) for y in (100, 130)]     # two real cells, 30 apart
    # stuck on the next cell, creeping one step a line: still a loop
    stuck = [_spot_line("Yes", 160 + i) for i in range(20)]
    txt = head + "\n".join(real + stuck)
    at = find_loop(txt)
    assert at is not None
    assert txt[:at].count("Yes") == 3 and "LOC_130" in txt[:at]
    # a run longer than the tail window: the walk back stops at the real cells too
    stuck = [_spot_line("Yes", 160 + i % 3) for i in range(80)]
    txt = head + "\n".join(real + stuck)
    assert len(txt) > _TAIL_WINDOW + len(head) + 200
    at = find_loop(txt)
    assert at is not None and txt[:at].count("Yes") == 3


def _words_page():
    w = lambda t, x, y: (t, [float(x), float(y), float(x + 80), float(y + 20)])
    words = [w("Alpha", 10, 10), w("Omega", 530, 10), w("Beta", 10, 40), w("Psi", 530, 40),
             w("Caption", 10, 410),
             w("Header", 10, 432)]            # table header, center 2 px below the caption box
    blocks = [{"label": "text", "box": [0, 0, 500, 70]},
              {"label": "text", "box": [520, 0, 1000, 70]},
              {"label": "figure_title", "box": [0, 405, 1000, 435]},
              {"label": "table", "box": [0, 438, 1000, 800]}]
    return words, blocks


def test_fast_digital_routed_regions_keep_block_order_and_stay_out_of_tables():
    import asyncio

    from PIL import Image

    from paddleocr_service import regions

    words, blocks = _words_page()
    [text_reg, _] = regions.plan(blocks)
    assert len(text_reg.blocks) == 3          # the two columns and the caption merged
    img = Image.new("RGB", (1000, 800), "white")
    img.paste((0, 0, 0), (10, 432, 90, 452))  # ink in the table, so it is read
    fake = _FakeEngine(blocks, text="Header")
    out = asyncio.run(regions.read_page(fake, img, blocks, 100, words=words, fast_digital=True))
    md = out["markdown"]
    # column by column, as the layout reads them; not "Alpha Omega / Beta Psi"
    assert [md.index(t) for t in ("Alpha", "Beta", "Omega", "Psi")] == sorted(
        md.index(t) for t in ("Alpha", "Beta", "Omega", "Psi"))
    # the table's header stays with the table: not copied with the caption, and checked
    assert md.count("Header") == 1 and md.endswith("Caption\n\nHeader") and fake.calls == ["table"]
    assert out["_check"]["skip_words"] == [0, 1, 2, 3, 4]


def test_content_box_keeps_ink_the_layout_missed():
    from PIL import Image, ImageDraw

    from paddleocr_service import regions

    img = Image.new("L", (1000, 1400), 255)
    d = ImageDraw.Draw(img)
    d.rectangle([100, 100, 900, 600], fill=0)      # the detected text block
    d.rectangle([700, 1250, 860, 1300], fill=90)   # a stamp the layout model missed
    img.putpixel((5, 1395), 0)                     # a lone speck does not count
    blocks = [{"label": "text", "box": [100, 100, 900, 600]}]
    assert regions.content_box(blocks, img.size)[3] < 700
    cbox = regions.content_box(blocks, img.size, img=img)
    assert cbox is not None and cbox[3] >= 1300 and cbox[0] > 5


def test_time_budget_stop_ignores_an_unread_page_that_fails(monkeypatch):
    import asyncio

    from paddleocr_service import app

    fake = _FakeEngine([])
    fake.batch_size = 1
    monkeypatch.setattr(app, "engine", fake)
    real = documents.DocumentSource.load_slice

    def load_slice(self, start, stop):
        if start > 0:
            raise documents.DocumentError("page 2 is broken")
        return real(self, start, stop)

    monkeypatch.setattr(documents.DocumentSource, "load_slice", load_slice)
    data = (FIX / "sample.pdf").read_bytes()
    res = asyncio.run(app.parse(data, "sample.pdf", layout=False, time_budget=1e-6))
    assert [p["page"] for p in res["pages"]] == [1] and res["stopped_by"] == "time_budget"
