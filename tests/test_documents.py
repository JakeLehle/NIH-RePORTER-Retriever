"""Reading Specific Aims from .txt / .docx / .pdf."""

from pathlib import Path

import pytest

from nih_reporter.documents import DocumentError, clean_text, read_document

DATA = Path(__file__).parent / "data"


def test_docx_includes_tables():
    text = read_document(DATA / "aims_example.docx")
    assert text.startswith("Specific Aims")
    assert "massively parallel reporter assays" in text
    assert "Aim 2. Link variants to target genes with CRISPR screens." in text  # from a table


def test_pdf_joins_hyphens_and_drops_page_numbers():
    text = read_document(DATA / "aims_example.pdf")
    assert "gene regulation in human cells" in text
    assert "Aim 2. Link variants to genes with CRISPR screens." in text
    assert "Page 2 of 2" not in text and "\n1\n" not in f"\n{text}\n"


def test_txt_and_encodings(tmp_path):
    (tmp_path / "a.txt").write_bytes("Aims – café\n\n\n\nAim 1.".encode("cp1252"))
    assert read_document(tmp_path / "a.txt") == "Aims – café\n\nAim 1."


def test_errors(tmp_path):
    with pytest.raises(DocumentError, match="image-only"):
        read_document(DATA / "blank.pdf")
    (tmp_path / "old.doc").write_bytes(b"x")
    with pytest.raises(DocumentError, match="Save it as .docx"):
        read_document(tmp_path / "old.doc")
    (tmp_path / "x.rtf").write_text("x")
    with pytest.raises(DocumentError, match="unsupported"):
        read_document(tmp_path / "x.rtf")
    with pytest.raises(DocumentError, match="not found"):
        read_document(tmp_path / "missing.pdf")


def test_clean_text():
    assert clean_text("enhan-\n cer  activity\n3\nPage 4\nnext") == "enhancer activity\nnext"
    assert clean_text("well-known") == "well-known"
