"""Turn a saved answer into a file: Word, PDF or Markdown.

The answer is Markdown already. The question becomes the title, and the sources are listed at
the end. Nothing is downloaded: a picture in an answer is replaced by its description.
"""

import io
import re
from typing import Literal

import pymupdf
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from markdown_it import MarkdownIt
from markdown_it.common.utils import escapeHtml
from markdown_it.token import Token
from markdown_it.tree import SyntaxTreeNode

from schemas.chat import ChatMessageOut
from services.conversation_store import make_title

ExportFormat = Literal["docx", "pdf", "md"]

MEDIA_TYPES: dict[str, str] = {
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pdf": "application/pdf",
    "md": "text/markdown; charset=utf-8",
}

MAX_PDF_PAGES = 300  # an answer is a few pages; this only stops a layout that never ends

# Characters that Word files cannot contain.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_MARKDOWN_SIGNS = re.compile(r"([\\`*_{}\[\]<>#|~])")
_WEB_LINK = re.compile(r"(https?://|mailto:)", re.IGNORECASE)
_RESERVED_NAMES = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\.|$)", re.IGNORECASE)

_parser = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])
_parser.add_render_rule("image", lambda self, tokens, i, options, env: escapeHtml(tokens[i].content))


def export(question: str, answer: ChatMessageOut, kind: ExportFormat) -> bytes:
    """The file's content."""
    title = make_title(question)
    text = _CONTROL.sub("", _markdown(title, question, answer))
    if kind == "docx":
        return _WordFile(title).build(text)
    if kind == "pdf":
        return _pdf(title, text)
    return text.encode("utf-8")


def file_name(question: str, kind: ExportFormat) -> str:
    """A name made from the question that every system accepts. Khmer letters are kept."""
    name = re.sub(r'[\\/:*?"<>|…\x00-\x1f\x7f]', " ", make_title(question))
    name = re.sub(r"\s+", " ", name).strip(" .") or "answer"
    if _RESERVED_NAMES.match(name):
        name = f"answer {name}"
    return f"{name}.{kind}"


# --- Markdown --------------------------------------------------------------


def _escape(text: str) -> str:
    """Text as it is, on one line: its signs must not count as Markdown."""
    return _MARKDOWN_SIGNS.sub(r"\\\1", re.sub(r"\s+", " ", text).strip())


def _markdown(title: str, question: str, answer: ChatMessageOut) -> str:
    parts = [f"# {_escape(title)}"]
    if title.endswith("…"):  # the title is shortened, so give the whole question as well
        parts.append("> " + _escape(question))
    parts.append(answer.content.strip())

    sources = []
    for source in answer.sources:
        unit = "slide" if source.filename.lower().endswith(".pptx") else "page"
        place = f", {unit} {source.page}" if source.page else ""
        sources.append(f"- \\[{source.index}\\] {_escape(source.filename)}{place}")
    for page in answer.web_sources:
        url = re.sub(r"[\s<>]", lambda m: f"%{ord(m[0]):02X}", page.url)
        sources.append(f"- \\[{page.index}\\] [{_escape(page.title) or 'Web page'}](<{url}>)")
    if sources:
        parts += ["## Sources", "\n".join(sources)]
    parts.append("*Written by DocuMind AI. Check important facts.*")
    return "\n\n".join(parts) + "\n"


def _parse(text: str) -> list[Token]:
    """The parts of a Markdown text. Links that lead nowhere in a file, such as #top, become
    plain text."""
    tokens = _parser.parse(text)
    for token in tokens:
        kept: list[Token] = []
        usable = True
        for child in token.children or []:
            if child.type == "link_open":
                usable = bool(_WEB_LINK.match(str(child.attrs.get("href", ""))))
            if usable or child.type not in ("link_open", "link_close"):
                kept.append(child)
        if token.children:
            token.children = kept
    return tokens


# --- PDF -------------------------------------------------------------------

# The fonts are the ones inside PyMuPDF. They include Khmer, so a PDF looks the same everywhere.
_PDF_CSS = """
body { font-family: sans-serif; font-size: 11pt; line-height: 1.45; color: #17201b; }
h1 { font-size: 18pt; } h2 { font-size: 14pt; } h3, h4, h5, h6 { font-size: 12pt; }
code { font-family: monospace; font-size: 9.5pt; }
pre { font-family: monospace; font-size: 9.5pt; white-space: pre-wrap;
      background-color: #f0f2ee; padding: 8pt; }
table { border-collapse: collapse; }
th, td { border: 1px solid #999999; padding: 4pt; }
blockquote { color: #48544c; margin-left: 12pt; }
"""


def _pdf(title: str, text: str) -> bytes:
    html = _parser.renderer.render(_parse(text), _parser.options, {})
    story = pymupdf.Story(html=html, user_css=_PDF_CSS)
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    page = pymupdf.paper_rect("a4")
    positions: list = []  # where the links are: PyMuPDF adds them afterwards
    for number in range(1, MAX_PDF_PAGES + 1):
        device = writer.begin_page(page)
        more, _filled = story.place(page + (56, 56, -56, -56))
        story.element_positions(lambda found: positions.append(found), {"page_num": number})
        story.draw(device)
        writer.end_page()
        if not more:
            break
    writer.close()
    with pymupdf.open("pdf", buffer.getvalue()) as document:
        pymupdf.Story.add_pdf_links(document, positions)
        document.set_metadata({"title": title, "creator": "DocuMind AI"})
        return document.tobytes(garbage=3, deflate=True)


# --- Word ------------------------------------------------------------------

_KHMER_FONT = "Leelawadee UI"  # part of Windows
_KHMER = re.compile(r"([\u1780-\u17ff\u19e0-\u19ff\u200b-\u200d]+)")
_CODE_FONT = "Consolas"


class _WordFile:
    """Writes the parts of a Markdown text into a Word document."""

    def __init__(self, title: str) -> None:
        self._doc = Document()
        self._doc.core_properties.title = title
        self._doc.core_properties.author = "DocuMind AI"

    def build(self, text: str) -> bytes:
        self._blocks(SyntaxTreeNode(_parse(text)).children)
        buffer = io.BytesIO()
        self._doc.save(buffer)
        return buffer.getvalue()

    def _blocks(self, nodes: list[SyntaxTreeNode], level: int = 0, style: str | None = None) -> None:
        """`level` is how deep inside lists the blocks are."""
        for node in nodes:
            if node.type == "heading":
                paragraph = self._doc.add_heading(level=min(int(node.tag[1]), 4))
                self._inline(paragraph, node)
            elif node.type == "paragraph":
                self._inline(self._doc.add_paragraph(style=style), node)
            elif node.type in ("bullet_list", "ordered_list"):
                self._list(node, min(level + 1, 3))
            elif node.type in ("fence", "code_block"):
                self._code(node.content.rstrip("\n"), level)
            elif node.type == "blockquote":
                self._blocks(node.children, level, "Quote")
            elif node.type == "table":
                self._table(node)
            elif node.type == "hr":
                self._doc.add_paragraph("* * *").alignment = WD_ALIGN_PARAGRAPH.CENTER

    def _list(self, node: SyntaxTreeNode, level: int) -> None:
        ordered = node.type == "ordered_list"
        suffix = "" if level == 1 else f" {level}"
        style = f"List {'Number' if ordered else 'Bullet'}{suffix}"
        number = self._new_numbering(style, int(node.attrs.get("start", 1))) if ordered else None
        for item in node.children:
            rest = item.children
            paragraph = self._doc.add_paragraph(style=style)
            if number is not None:
                properties = paragraph._p.get_or_add_pPr().get_or_add_numPr()
                properties.get_or_add_ilvl().val = 0
                properties.get_or_add_numId().val = number
            if rest and rest[0].type == "paragraph":
                self._inline(paragraph, rest[0])
                rest = rest[1:]
            self._blocks(rest, level, f"List Continue{suffix}")

    def _new_numbering(self, style: str, start: int) -> int:
        """Numbering that begins at `start`: otherwise every list would count on from the last."""
        numbering = self._doc.part.numbering_part.element
        used = self._doc.styles[style].element.pPr.numPr.numId.val
        abstract = next(n.abstractNumId.val for n in numbering.num_lst if n.numId == used)
        number = numbering.add_num(abstract)
        number.add_lvlOverride(ilvl=0).add_startOverride(start)
        return number.numId

    def _code(self, text: str, level: int) -> None:
        paragraph = self._doc.add_paragraph()
        paragraph.paragraph_format.left_indent = Inches(0.25 * level)
        shade = OxmlElement("w:shd")
        for name, value in (("val", "clear"), ("color", "auto"), ("fill", "F0F2EE")):
            shade.set(qn(f"w:{name}"), value)
        paragraph._p.get_or_add_pPr().insert_element_before(
            shade, "w:tabs", "w:spacing", "w:ind", "w:jc", "w:rPr"
        )
        for run in self._write(paragraph, text):
            self._code_font(run)

    @staticmethod
    def _write(paragraph, text: str) -> list:
        """Add text, with line ends as line breaks. Khmer gets its own font: the one that Word
        picks by itself is tiny, and unreadable in bold."""
        runs = []
        for piece in filter(None, _KHMER.split(text)):
            run = paragraph.add_run(piece)
            if _KHMER.match(piece):
                run.font.name = _KHMER_FONT
                run._r.rPr.rFonts.set(qn("w:cs"), _KHMER_FONT)
            runs.append(run)
        return runs

    @staticmethod
    def _code_font(run) -> None:
        if run.font.name != _KHMER_FONT:
            run.font.name = _CODE_FONT
        run.font.size = Pt(9.5)

    def _table(self, node: SyntaxTreeNode) -> None:
        rows = [row for part in node.children for row in part.children]
        table = self._doc.add_table(rows=len(rows), cols=len(rows[0].children), style="Table Grid")
        for row, cells in zip(rows, table.rows):
            for source, cell in zip(row.children, cells.cells):
                paragraph = cell.paragraphs[0]
                self._inline(paragraph, source, bold=source.type == "th")
                side = str(source.attrs.get("style", "")).removeprefix("text-align:")
                if side in ("center", "right"):
                    paragraph.alignment = getattr(WD_ALIGN_PARAGRAPH, side.upper())
        self._doc.add_paragraph()  # room below the table

    def _inline(self, paragraph, node: SyntaxTreeNode, link=None, **look: bool) -> None:
        """Write text with its looks. `link` is the Word element that the text belongs in."""
        for part in node.children:
            if part.type == "inline":
                self._inline(paragraph, part, link, **look)
            elif part.type in ("strong", "em", "s"):
                name = {"strong": "bold", "em": "italic", "s": "strike"}[part.type]
                self._inline(paragraph, part, link, **{**look, name: True})
            elif part.type == "link":
                target = OxmlElement("w:hyperlink")
                address = paragraph.part.relate_to(
                    str(part.attrs["href"]), RELATIONSHIP_TYPE.HYPERLINK, is_external=True
                )
                target.set(qn("r:id"), address)
                paragraph._p.append(target)
                self._inline(paragraph, part, target, **look)
            else:
                text = {"softbreak": " ", "hardbreak": "\n"}.get(part.type, part.content)
                for run in self._write(paragraph, text):
                    # Word keeps separate settings for scripts such as Khmer ("cs")
                    if look.get("bold"):
                        run.font.bold = run.font.cs_bold = True
                    if look.get("italic"):
                        run.font.italic = run.font.cs_italic = True
                    if look.get("strike"):
                        run.font.strike = True
                    if part.type == "code_inline":
                        self._code_font(run)
                    if link is not None:
                        run.font.underline = True
                        link.append(run._r)
