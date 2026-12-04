from pathlib import Path

import pytest

from paddleocr_service import documents, postprocess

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
    total, pages = documents.load_pages(data, "sample.pdf", "1,3")
    assert total == 3 and [p for p, _ in pages] == [1, 3]
    _, [(_, full)] = documents.load_pages(data, "sample.pdf", "1")
    _, [(_, half)] = documents.load_pages(data, "sample.pdf", "1", crop=[0, 0, 0.5, 1])
    assert abs(half.size[0] - full.size[0] / 2) <= 1 and half.size[1] == full.size[1]
    with pytest.raises(ValueError):
        documents.load_pages(data, "sample.pdf", None, max_pages=2)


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
