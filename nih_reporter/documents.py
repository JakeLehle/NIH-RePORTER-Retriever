"""Read the text of a Specific Aims document (.txt, .docx or .pdf) for Matchmaker."""

from __future__ import annotations

import re
from pathlib import Path

SUPPORTED = (".txt", ".md", ".docx", ".pdf")


class DocumentError(ValueError):
    pass


def _read_txt(path: Path) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    raise DocumentError(f"Could not decode {path.name} as text")


def _read_docx(path: Path) -> str:
    try:
        import docx  # python-docx
    except ImportError as err:  # pragma: no cover
        raise DocumentError("Reading .docx needs python-docx: pip install python-docx") from err
    doc = docx.Document(str(path))
    parts = [p.text for p in doc.paragraphs]
    # text in tables (some aims pages put the aims in a table)
    for table in doc.tables:
        for row in table.rows:
            cells = []
            for cell in row.cells:
                if cell.text not in cells:  # merged cells repeat their text
                    cells.append(cell.text)
            parts.append(" ".join(cells))
    return "\n".join(parts)


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as err:  # pragma: no cover
        raise DocumentError("Reading .pdf needs pypdf: pip install pypdf") from err
    try:
        reader = PdfReader(str(path))
    except Exception as err:  # pypdf raises a variety of errors for broken files
        raise DocumentError(f"Could not open {path.name} as a PDF: {err}") from err
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as err:
            raise DocumentError(f"{path.name} is password-protected") from err
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def clean_text(text: str) -> str:
    """Tidy extracted text: re-join words hyphenated across lines, drop lines that
    are only a page number, and collapse whitespace."""
    text = text.replace("­", "")                      # soft hyphens
    text = re.sub(r"(\w)-[ \t]*\n[ \t]*(\w)", r"\1\2", text)  # regu-\nlation -> regulation
    lines = []
    for line in text.splitlines():
        line = line.strip()
        if re.fullmatch(r"(page\s*)?\d{1,3}(\s*(of|/)\s*\d{1,3})?", line, flags=re.I):
            continue  # "3", "Page 3", "3 of 4"
        lines.append(line)
    text = "\n".join(lines)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def read_document(path: str | Path) -> str:
    """Return the cleaned text of a .txt/.md, .docx or .pdf file."""
    path = Path(path)
    if not path.exists():
        raise DocumentError(f"File not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".doc":
        raise DocumentError(f"{path.name}: old Word .doc files are not supported. "
                            "Save it as .docx or PDF and try again.")
    if suffix in (".txt", ".md", ""):
        raw = _read_txt(path)
    elif suffix == ".docx":
        raw = _read_docx(path)
    elif suffix == ".pdf":
        raw = _read_pdf(path)
    else:
        raise DocumentError(f"{path.name}: unsupported file type '{suffix}'. "
                            f"Use one of: {', '.join(SUPPORTED)}")
    text = clean_text(raw)
    if not text:
        hint = (" It may be a scanned, image-only PDF: export it with a text layer, "
                "or paste the text into a .txt file.") if suffix == ".pdf" else ""
        raise DocumentError(f"No text found in {path.name}.{hint}")
    return text
