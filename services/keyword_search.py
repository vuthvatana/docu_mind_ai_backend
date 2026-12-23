"""Keyword search (BM25) over the stored chunks.

Vector search finds passages with a similar meaning, but can miss exact names, codes and
numbers. Keyword search is good at exactly those, so retrieval combines the two.
"""

import math
import re
import threading
from collections import Counter, OrderedDict
from dataclasses import dataclass

from services import vector_store
from services.vector_store import RetrievedChunk

K1, B = 1.5, 0.75  # the usual BM25 constants
MAX_CACHED_DOCUMENTS = 200
MIN_SHARE_OF_BEST = 0.2  # weaker matches only share common words, and would crowd out good ones

# Scripts written without spaces between words (Thai, Lao, Burmese, Khmer, Chinese, Japanese).
_UNSPACED = re.compile(r"[฀-໿က-႟ក-៓ៗ-៟぀-ヿ㐀-鿿]+")
_WORD = re.compile(r"[^\W_]+(?:[-./][^\W_]+)*")
_STOPWORDS = frozenset(
    "a an and any are as at be been but by can could did do does for from had has have how i if in "
    "into is it its me my of on or our should so that the their them then there these they this to "
    "was we were what when where which who whom whose why will with would you your".split()
)


def tokenize(text: str) -> list[str]:
    """Split text into searchable terms. "AX-204" gives ax-204, ax and 204."""
    text = text.lower().replace("​", "")  # some Khmer text has invisible word breaks
    tokens: list[str] = []
    for run in _UNSPACED.findall(text):
        # Without spaces we cannot see the words, so overlapping pieces stand in for them.
        size = 2 if run[0] >= "぀" else 3
        tokens.extend(run[i : i + size] for i in range(max(1, len(run) - size + 1)))
    for word in _WORD.findall(_UNSPACED.sub(" ", text)):
        parts = re.split(r"[-./]", word)
        tokens.extend(t for t in ([word, *parts] if len(parts) > 1 else parts) if t not in _STOPWORDS)
    return tokens


@dataclass
class _Entry:
    chunk: RetrievedChunk
    counts: Counter[str]
    length: int


_lock = threading.Lock()
_cache: OrderedDict[str, tuple[int, list[_Entry]]] = OrderedDict()


def _entries(document_id: str) -> list[_Entry]:
    """The tokenized chunks of a document, cached until the document is indexed again."""
    revision = vector_store.revision(document_id)
    with _lock:
        cached = _cache.get(document_id)
        if cached and cached[0] == revision:
            _cache.move_to_end(document_id)
            return cached[1]
    entries = []
    for chunk in vector_store.get_chunks(document_id):
        tokens = tokenize(chunk.text)
        entries.append(_Entry(chunk, Counter(tokens), len(tokens)))
    with _lock:
        _cache[document_id] = (revision, entries)
        _cache.move_to_end(document_id)
        while len(_cache) > MAX_CACHED_DOCUMENTS:
            _cache.popitem(last=False)
    return entries


def search(question: str, document_ids: list[str], limit: int) -> list[RetrievedChunk]:
    """Return the chunks that best match the words of the question, best first."""
    terms = set(tokenize(question))
    if not terms:
        return []
    entries = [entry for document_id in document_ids for entry in _entries(document_id)]
    if not entries:
        return []
    average = sum(e.length for e in entries) / len(entries) or 1

    weights = {}
    for term in terms:
        found = sum(term in e.counts for e in entries)
        if found:  # rare words say more about what is being looked for
            weights[term] = math.log(1 + (len(entries) - found + 0.5) / (found + 0.5))

    scored = []
    for entry in entries:
        score = sum(
            weight * count * (K1 + 1) / (count + K1 * (1 - B + B * entry.length / average))
            for term, weight in weights.items()
            if (count := entry.counts[term])
        )
        if score > 0:
            scored.append((score, entry.chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunk for score, chunk in scored[:limit] if score >= scored[0][0] * MIN_SHARE_OF_BEST]
