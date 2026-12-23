"""The file agent: notices when a message asks for a Word, PDF or Markdown file.

Two kinds of requests:
- "make it into pdf": the file is made from the previous answer, exactly as it is. No model
  is asked, because a model writes the text again instead of converting it.
- "create a recap of ... as a pdf": the question is answered as usual, without the words about
  the file, and the answer is then offered as a file.

It works with rules, so it is instant. services/answer_export.py makes the file itself.
"""

import re
from dataclasses import dataclass

from schemas.chat import ChatMessageOut, FileOffer
from services.answer_export import ExportFormat
from services.conversation_store import make_title

LABELS: dict[str, str] = {"docx": "Word", "pdf": "PDF", "md": "Markdown"}


@dataclass
class FileRequest:
    format: ExportFormat
    question: str  # the message without the words about the file
    only_file: bool  # nothing else is asked: "make it into pdf"
    position: int | None = None  # "the first answer": 0, "the second": 1; None: the last one


# Not inside a name or address: report.pdf, pdf-tools. Khmer letters may touch the word.
_NOT_BEFORE = r"(?<![a-z0-9./\\-])"
_NOT_AFTER = r"(?![a-z0-9-]|['’]s\b)"
_KIND = r"(?:\s+(?:files?|documents?|docs?|format|version))?"
_WORD = r"(?:ms\s+|microsoft\s+)?word"
_FORMAT = (
    rf"{_NOT_BEFORE}(?:pdfs?|docx|markdown|{_WORD}(?=\s+(?:files?|documents?|docs?|format|version)\b))"
    rf"{_NOT_AFTER}{_KIND}"
)
_SMALL = r"(?:an?\s+|one\s+|the\s+|another\s+)?"

# "as a pdf", "into Word": these words are left out of the question.
_AS_FILE = re.compile(
    rf"""\b(?:as|into|to|in)\s+(?:an?\s+|one\s+)?(?:(?:single|short|nice|new|separate|downloadable)\s+)?
        (?:{_FORMAT} | (?<!\bin\sa\s){_NOT_BEFORE}{_WORD}{_NOT_AFTER}(?!\s+for\b)(?=\s*(?:$|[.,;:!?]|and\b|please\b)))
    | (?:ទៅ)?ជា\s*(?:ឯកសារ\s*)?{_NOT_BEFORE}(?:pdf|word|docx){_NOT_AFTER}""",
    re.IGNORECASE | re.VERBOSE,
)
# "create a pdf about ...": here the word for the file becomes "document".
_MAKE_FILE = re.compile(
    rf"""\b(?:make|create|generate|write|give|produce|build|prepare|want|need|export|download|get|send)\s+
        (?:(?:me|us|it|that|this)\s+)?{_SMALL}
        (?:(?!(?:of|from|in|on|to|with|about|my|your|the|this|that|each|every|as|into)\s)[\w-]+\s+){{0,3}}?
        (?P<file>{_FORMAT})
    | (?:បង្កើត|ធ្វើ|បម្លែង|ចង់បាន|សរសេរ)[^.។\n]{{0,40}}?(?P<khmer>{_NOT_BEFORE}(?:pdf|word|docx){_NOT_AFTER})""",
    re.IGNORECASE | re.VERBOSE,
)
# "create a recap of the president pdf"
_AT_END = re.compile(
    rf"""\b(?:make|create|generate|write|prepare|give|recap|summari[sz]e)\b[^\n]{{2,300}}?
        \b(?!(?:my|the|this|that|these|an?|your|each|every|both|uploaded|of|from|in|on|about|and|or)\s)
        [\w-]+\s+(?P<file>{_FORMAT})\W*$""",
    re.IGNORECASE | re.VERBOSE,
)

# "... and save it" (as a pdf), "... Make it" (a pdf): left in the question, a model would
# explain how to save files.
_SAVE_IT = re.compile(
    r"""(?:[,;]?\s*\b(?:and|then|also|please)\b)*\s*\b(?:save|export|make|turn|convert|give|put|send|download|change)
        (?:\s+(?:it|that|this|them|me|us))+\s*(?:an?\s+|the\s+)?$""",
    re.IGNORECASE | re.VERBOSE,
)

_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_QUESTION = re.compile(
    r"\s*(?:how|what|why|which|who|when|where|is|are|does|did|explain)\b", re.IGNORECASE
)
_NEGATED = re.compile(r"(?:\bdon['’]?t|\bnot|\bno|\bwithout|\binstead\s+of|\bnever|កុំ)\b[^.!?\n]{0,25}$", re.IGNORECASE)
_PROGRAMMING = re.compile(r"\b(?:script|code|function|program|library|api)\b", re.IGNORECASE)

# With only these words left, the message asks for nothing but the file.
_FILLER = set(
    """a an the one i me us you we it its that this these those them all whole same here
    make turn convert create save export give put write generate download send change get do
    prepare produce build want need have can could would will like may please pls now ok okay yes
    and also just then again too so is be for of as into to in from with let lets let's
    file files document documents doc docs format version pdf pdfs word docx markdown ms microsoft
    answer response reply recap summary report text chat message above last previous thanks
    thank hey hi first second third 1st 2nd 3rd question""".split()
)
_KHMER_FILLER = re.compile(
    "សូម|ជួយ|បង្កើត|ធ្វើ|បម្លែង|រក្សាទុក|ចង់បាន|សរសេរ|ទៅជា|ជា|ទៅ|ឯកសារ|ចម្លើយ|អត្ថបទ|សង្ខេប|"
    "ឱ្យ|ឲ្យ|ខ្ញុំ|វា|នេះ|នោះ|មួយ|បាន|តើ|អាច|ទេ|ខាងលើ|[។៖\u200b]"
)
_EARLIER_TEXT = re.compile(
    r"\b(?:that|this|the|your|last|previous|above)\s+(?:(?:last|previous|above)\s+)?"
    r"(?:recap|summary|answer|response|reply|text|list|table|report)\b",
    re.IGNORECASE,
)
_ORDINAL = re.compile(r"\b(?:(first|1st)|(second|2nd)|(third|3rd))\b", re.IGNORECASE)
_CONVERT = re.compile(r"\b(?:turn|convert|export|save|put|change)\b", re.IGNORECASE)
_KHMER = re.compile(r"[\u1780-\u17ff]")
_WRAPPED = re.compile(r"```(?:markdown|md)[ \t]*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


def _format(text: str) -> ExportFormat:
    text = text.lower()
    return "pdf" if "pdf" in text else "md" if "markdown" in text else "docx"


def read_request(message: str) -> FileRequest | None:
    """What file the message asks for, or None. Questions about PDFs do not count, nor does
    code that has to make one."""
    # Addresses are hidden, with the same length, so that a link to a PDF is no request.
    text = _URL.sub(lambda m: "x" * len(m[0]), message)
    as_file = True
    match = _AS_FILE.search(text)
    if not match:
        as_file = False
        match = _MAKE_FILE.search(text) or _AT_END.search(text)
    if not match:
        return None
    before = text[: match.start()]
    sentence = re.split(r"[.!?\n]", before)[-1] + match[0]
    if _QUESTION.match(sentence) or _NEGATED.search(before) or _PROGRAMMING.search(text):
        return None

    if as_file:
        start, end, instead = match.start(), match.end(), ""
    else:
        group = "file" if match.groupdict().get("file") else "khmer"
        start, end = match.span(group)
        instead = "document" if match.re is _MAKE_FILE and group == "file" else ""
    kept = _SAVE_IT.sub("", message[:start])
    if kept != message[:start] and kept.strip():
        instead = ""
    else:
        kept = message[:start]
    rest = message[end:]
    if not instead and re.match(r"\s*[.,;:!?]", rest):  # no "done? ." and no " ,"
        kept = kept.rstrip()
        rest = re.sub(r"^\s*[.,;:!?]+" if kept.endswith((".", "!", "?")) else r"^\s+", "", rest)
    question = re.sub(r"[ \t]{2,}", " ", kept + instead + rest).strip(" ,;:")

    words = re.findall(r"[^\W_]+(?:['’][a-z]+)?", _KHMER_FILLER.sub(" ", text).lower())
    only_file = all(word.replace("’", "'") in _FILLER for word in words) or bool(
        _CONVERT.search(text) and _EARLIER_TEXT.search(text) and as_file
    )
    ordinal = _ORDINAL.search(text) if only_file else None
    position = ordinal.lastindex - 1 if ordinal and ordinal.lastindex else None
    return FileRequest(_format(match[0]), question or message, only_file, position)


def _only_file(message: str) -> bool:
    request = read_request(message)
    return bool(request and request.only_file)


def _is_note(message: ChatMessageOut) -> bool:
    """True for a reply that only says where the file of another answer is."""
    return bool(message.file and message.file.message_id)


def without_notes(history: list[ChatMessageOut]) -> list[ChatMessageOut]:
    """The conversation without requests for a file and the replies to them. The model would
    copy such a reply and say that a file is ready when there is none."""
    kept: list[ChatMessageOut] = []
    for message in history:
        if message.role == "assistant" and _is_note(message):
            if kept and kept[-1].role == "user":
                kept.pop()
        else:
            kept.append(message)
    return kept


def offer_previous(
    message: str, request: FileRequest, history: list[ChatMessageOut]
) -> tuple[str, FileOffer | None]:
    """The reply to "make it into pdf", and the file it offers: the last answer."""
    label, khmer = LABELS[request.format], bool(_KHMER.search(message))
    # Not the answers to "make it into pdf" from before this agent: a model wrote the text again.
    pairs = [
        (question, answer)
        for question, answer in zip(history, history[1:])
        if answer.role == "assistant" and answer.answered and answer.content.strip()
        and not _is_note(answer) and not _only_file(question.content)
    ]
    if not pairs:
        if khmer:
            return f"តើឯកសារ {label} គួរនិយាយអំពីអ្វី? សូមសួរសំណួរជាមុនសិន។", None
        return (
            f"There is no answer to save yet. What should the {label} file be about? "
            f'For example: "Create a recap of ... as a {label} file".'
        ), None
    last = len(pairs) - 1
    question, answer = pairs[last if request.position is None else min(request.position, last)]
    title = make_title(file_title(answer.question or question.content)).replace("*", "").replace("`", "")
    if khmer:
        text = f"ឯកសារ {label} របស់អ្នករួចរាល់ហើយ៖ «{title}»។ ចុច **Download {label}** ខាងក្រោម។ ឯកសារនឹងនៅក្នុងថត Downloads។"
    else:
        sources = ", with its sources" if answer.sources or answer.web_sources else ""
        text = (
            f'Your {label} file is ready. It contains the answer to "{title}"{sources}. '
            f"Click **Download {label}** below; your browser normally saves it in your Downloads folder."
        )
    return text, FileOffer(format=request.format, message_id=answer.id)


def unwrap(answer: str) -> str:
    """Small models like to put a whole document in a code block, which would show its signs
    instead of headings and bold text. Remarks around the document are left out."""
    match = _WRAPPED.search(answer)
    if not match or answer.count("```") != 2 or len(match[0]) < len(answer) / 2:
        return answer
    return match[1].strip()


def file_title(question: str) -> str:
    """The title for a file: the question, without "as a pdf"."""
    request = read_request(question)
    title = question if not request or request.only_file else request.question
    if title.endswith(".") and not title.endswith(".."):
        title = title[:-1]
    return title[:1].upper() + title[1:]
