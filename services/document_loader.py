"""Extract text from uploaded files.

Each file becomes a list of LangChain `Document` objects. PDFs produce one per page and
PowerPoint files one per slide, so we can cite page numbers later. Word, TXT, Markdown and
CSV files have no fixed pages and produce a single one.
"""

import csv
import io
import re
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from langchain_core.documents import Document

from config import settings
from services import ocr_service
from services.errors import DocumentProcessingError

# Extension -> file type. The type decides which loader reads the file.
FILE_TYPES = {
    ".pdf": "pdf",
    ".txt": "txt",
    ".docx": "docx",
    ".pptx": "pptx",
    ".md": "md",
    ".markdown": "md",
    ".csv": "csv",
}
# Word and PowerPoint files are zip archives that contain one of these.
OFFICE_PARTS = {"docx": "word/document.xml", "pptx": "ppt/presentation.xml"}
MAX_UNZIPPED_BYTES = 300 * 1024 * 1024
SCANNED_PAGE_MAX_CHARS = 20  # a page with an image and less text than this is a scan
MAX_CARRIED_CHARS = 400

Progress = Callable[[int, int], None]


@dataclass
class LoadedDocument:
    pages: list[Document]
    page_count: int | None  # None for files without pages
    warning: str | None = None  # something the user should know, such as skipped pages


# --- checks made during the upload -----------------------------------------


def check_contents(data: bytes, file_type: str) -> None:
    """Refuse files whose contents do not match their extension."""
    if file_type == "pdf":
        if data.lstrip()[:5] != b"%PDF-":
            raise DocumentProcessingError("This file is not a valid PDF.")
    elif file_type in OFFICE_PARTS:
        kind = "Word" if file_type == "docx" else "PowerPoint"
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                members = archive.infolist()
        except zipfile.BadZipFile as exc:
            raise DocumentProcessingError(f"This file is not a valid {kind} file.") from exc
        if OFFICE_PARTS[file_type] not in {member.filename for member in members}:
            raise DocumentProcessingError(f"This file is not a valid {kind} file.")
        # A small archive can unpack to gigabytes and exhaust the memory.
        if sum(member.file_size for member in members) > MAX_UNZIPPED_BYTES:
            raise DocumentProcessingError("This file is too large once it is unpacked.")
    elif b"\x00" in data[:8192]:
        raise DocumentProcessingError("This file does not look like plain text.")


# --- PDF -------------------------------------------------------------------


def load_pdf(path: Path, on_progress: Progress | None = None) -> LoadedDocument:
    texts: dict[int, str] = {}  # page number -> text
    scanned: list[int] = []
    warning = None
    try:
        with pymupdf.open(path) as pdf:
            if pdf.needs_pass:
                raise DocumentProcessingError(
                    "This PDF is password-protected. Remove the password and upload it again."
                )
            page_count = pdf.page_count
            # Page numbers are 1-based, as people see them in a PDF viewer.
            for number, page in enumerate(pdf, start=1):
                texts[number] = page.get_text("text").strip()
                if len(texts[number]) < SCANNED_PAGE_MAX_CHARS and page.get_images():
                    scanned.append(number)

            to_read = scanned[: settings.ocr_max_pages] if settings.ocr_available else []
            for done, number in enumerate(to_read, start=1):
                image = ocr_service.render(pdf[number - 1])
                texts[number] = ocr_service.read_image(image) or texts[number]
                if on_progress:
                    on_progress(done, len(to_read))
            skipped = len(scanned) - len(to_read)
    except DocumentProcessingError:
        raise
    except ocr_service.GeminiServiceError:
        raise
    except Exception as exc:  # PyMuPDF raises several error types for broken files
        raise DocumentProcessingError(
            "This PDF could not be read. The file may be corrupted."
        ) from exc

    pages = [
        Document(page_content=text, metadata={"page": number})
        for number, text in texts.items()
        if text
    ]
    if not pages:
        raise DocumentProcessingError(
            "No text was found in this PDF."
            + (
                " It is a scanned document, and reading scans (OCR) is switched off."
                if scanned and not settings.ocr_available
                else " The pages are empty or could not be read."
            )
        )
    if skipped:
        reason = (
            f"only {settings.ocr_max_pages} scanned pages are read per document (OCR_MAX_PAGES)"
            if settings.ocr_available
            else "reading scans (OCR) is switched off"
        )
        warning = f"{skipped} scanned page{'s were' if skipped > 1 else ' was'} skipped: {reason}."
    return LoadedDocument(carry_over_page_breaks(pages), page_count, warning)


_PAGE_NUMBER = re.compile(r"\n\s*(?:page\s+)?[-–]?\s*\d+\s*[-–]?(?:\s*(?:/|of)\s*\d+)?\s*$", re.I)
_SENTENCE_END = re.compile(r"[.!?។៕៖。！？][\"'”’)\]]*(?:\s|$)|[។៕]|\n\s*\n")


def unfinished_sentence(text: str) -> str:
    """The part of a page after its last full sentence, or "" if it ends with one."""
    text = _PAGE_NUMBER.sub("", text).rstrip()
    end = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.end()
    rest = text[end:].strip()
    if " | " in rest:  # a table, not a sentence
        return ""
    if len(rest) > MAX_CARRIED_CHARS:
        rest = rest[-MAX_CARRIED_CHARS:]
        rest = rest[rest.find(" ") + 1 :]
    return rest


def carry_over_page_breaks(pages: list[Document]) -> list[Document]:
    """Repeat a sentence that is cut by a page break at the start of the next page.

    Pages are split into chunks one by one, to keep exact page numbers. Without this, no
    chunk would contain the whole sentence.
    """
    result = []
    previous: Document | None = None
    for page in pages:
        text = page.page_content
        if previous and previous.metadata["page"] == page.metadata["page"] - 1:
            start = unfinished_sentence(previous.page_content)
            # A capital letter (or a heading) means that something new starts here.
            if start and not (text[0].isupper() or text[0] == "#"):
                text = f"{start} {text}"
        result.append(Document(page_content=text, metadata=page.metadata))
        previous = page
    return result


# --- Word and PowerPoint ---------------------------------------------------


def _table_text(table) -> str:
    lines = []
    for row in table.rows:
        cells = []
        previous = None
        for cell in row.cells:
            if cell._tc is not previous:  # a merged cell is listed once per column
                cells.append(" ".join(cell.text.split()))
            previous = cell._tc
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def load_docx(path: Path) -> LoadedDocument:
    import docx  # imported here because it is slow to load
    from docx.table import Table

    try:
        blocks = []
        for block in docx.Document(str(path)).iter_inner_content():
            if isinstance(block, Table):
                blocks.append(_table_text(block))
            else:
                text = block.text.strip()
                style = (block.style.name or "") if block.style else ""
                blocks.append(f"# {text}" if text and style.startswith(("Heading", "Title")) else text)
    except Exception as exc:
        raise DocumentProcessingError(
            "This Word file could not be read. It may be corrupted or password-protected."
        ) from exc
    text = "\n\n".join(block for block in blocks if block)
    if not text:
        raise DocumentProcessingError("No text was found in this Word file.")
    return LoadedDocument([Document(page_content=text, metadata={"page": None})], None)


def _shape_texts(shapes) -> list[str]:
    texts = []
    for shape in shapes:
        if hasattr(shape, "shapes"):  # a group
            texts.extend(_shape_texts(shape.shapes))
        elif getattr(shape, "has_table", False) and shape.has_table:
            texts.append(_table_text(shape.table))
        elif shape.has_text_frame:
            texts.append(shape.text_frame.text.strip())
    return [text for text in texts if text]


def load_pptx(path: Path) -> LoadedDocument:
    import pptx

    try:
        slides = list(pptx.Presentation(str(path)).slides)
        pages = []
        for number, slide in enumerate(slides, start=1):
            texts = _shape_texts(slide.shapes)
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                notes = slide.notes_slide.notes_text_frame.text.strip()
                if notes:
                    texts.append(f"Speaker notes: {notes}")
            if texts:
                pages.append(Document(page_content="\n\n".join(texts), metadata={"page": number}))
    except Exception as exc:
        raise DocumentProcessingError(
            "This PowerPoint file could not be read. It may be corrupted or password-protected."
        ) from exc
    if not pages:
        raise DocumentProcessingError("No text was found in this PowerPoint file.")
    return LoadedDocument(pages, len(slides))


# --- plain text, Markdown and CSV ------------------------------------------


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    check_contents(raw, "txt")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Older Windows text files are often cp1252. Replace anything unreadable.
        text = raw.decode("cp1252", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise DocumentProcessingError("This text file is empty.")
    return text


def load_txt(path: Path) -> LoadedDocument:
    return LoadedDocument([Document(page_content=_read_text(path), metadata={"page": None})], None)


def load_csv(path: Path) -> LoadedDocument:
    """Write every row as "Column: value" pairs, so a row makes sense on its own."""
    text = _read_text(path)
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    try:
        rows = [row for row in csv.reader(io.StringIO(text), dialect) if any(c.strip() for c in row)]
    except csv.Error as exc:
        raise DocumentProcessingError("This CSV file could not be read.") from exc
    if len(rows) < 2:
        return LoadedDocument([Document(page_content=text, metadata={"page": None})], None)
    header = [name.strip() or f"Column {i}" for i, name in enumerate(rows[0], start=1)]
    lines = []
    for number, row in enumerate(rows[1:], start=1):
        names = header + [f"Column {i}" for i in range(len(header) + 1, len(row) + 1)]
        pairs = [f"{name}: {' '.join(v.split())}" for name, v in zip(names, row) if v.strip()]
        lines.append(f"Row {number}. " + "; ".join(pairs))
    return LoadedDocument([Document(page_content="\n".join(lines), metadata={"page": None})], None)


def load_document(
    path: Path, file_type: str, on_progress: Progress | None = None
) -> LoadedDocument:
    """Read a file. `on_progress(done, total)` is called while scanned pages are read."""
    if file_type == "pdf":
        return load_pdf(path, on_progress)
    loaders = {"txt": load_txt, "md": load_txt, "csv": load_csv, "docx": load_docx, "pptx": load_pptx}
    if file_type not in loaders:
        raise DocumentProcessingError(f"Unsupported file type: {file_type}")
    return loaders[file_type](path)
