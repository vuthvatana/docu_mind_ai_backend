"""Split page-sized Documents into overlapping chunks for embedding."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from services import app_settings

# Raise this when files are read or split differently, so Settings offers to re-index.
INDEX_VERSION = 2

# Tried in order. Khmer text has no spaces between words, but ends sentences with ។ or ៕
# and may contain invisible word breaks (U+200B).
SEPARATORS = ["\n\n", "\n", "។", "៕", "。", ". ", "! ", "? ", "\u200b", " ", ""]


def split_documents(
    pages: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split pages into chunks. Each chunk keeps its page number in metadata.

    The splitter prefers to break on paragraphs, then lines, then sentences,
    then words, so chunks stay readable. Overlap repeats the end of one chunk
    at the start of the next so ideas are not cut in half. Sizes default to the
    values saved in Settings.
    """
    current = app_settings.get()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or current.chunk_size,
        chunk_overlap=current.chunk_overlap if chunk_overlap is None else chunk_overlap,
        separators=SEPARATORS,
        keep_separator="end",  # a full stop belongs to the sentence before it
    )
    chunks = splitter.split_documents(pages)

    # Drop whitespace-only chunks and number the rest in reading order.
    chunks = [chunk for chunk in chunks if chunk.page_content.strip()]
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
    return chunks
