"""The web tools of the web agent: search, and read one page as plain text.

Search uses Tavily (the whole web) when TAVILY_API_KEY is set. Without a key it uses
Wikipedia's public API, which needs no account.
"""

import ipaddress
import re
import socket
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import httpx

from config import settings

MAX_RESULTS = 5
MAX_SNIPPET_CHARS = 1000
MAX_PAGE_CHARS = 20_000
MAX_PAGE_BYTES = 2 * 1024 * 1024
MAX_REDIRECTS = 4
TIMEOUT_SECONDS = 10.0
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; document-assistant/1.0)"}


class WebSearchError(Exception):
    """A search failed or a page could not be read. The message is safe to show."""


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


def provider() -> str:
    return "tavily" if settings.tavily_api_key.strip() else "wikipedia"


def search(query: str, language: str = "en") -> list[SearchResult]:
    """Search the web. `language` picks the Wikipedia edition; Tavily does not need it."""
    try:
        if provider() == "tavily":
            found = _search_tavily(query)
        else:
            found = _search_wikipedia(query, language)
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if code in (401, 403) and provider() == "tavily":
            raise WebSearchError("Tavily rejected TAVILY_API_KEY in backend/.env.") from exc
        if code in (429, 432, 433):  # 432 and 433 are Tavily's plan limits
            raise WebSearchError("The web search limit was reached.") from exc
        raise WebSearchError("The web search service returned an error.") from exc
    except httpx.HTTPError as exc:
        raise WebSearchError("The web search service could not be reached.") from exc
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise WebSearchError("The web search service sent an unexpected reply.") from exc
    return [r for r in found if urlsplit(r.url).scheme in ("http", "https")][:MAX_RESULTS]


def _search_tavily(query: str) -> list[SearchResult]:
    response = httpx.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {settings.tavily_api_key.strip()}"},
        json={"query": query[:400], "max_results": MAX_RESULTS},
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return [
        SearchResult(
            r.get("title") or r["url"], r["url"], (r.get("content") or "")[:MAX_SNIPPET_CHARS]
        )
        for r in response.json()["results"]
    ]


def _search_wikipedia(query: str, language: str) -> list[SearchResult]:
    if not re.fullmatch(r"[a-z]{2,3}", language):  # it becomes part of the host name
        language = "en"
    response = httpx.get(
        f"https://{language}.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "generator": "search",
            "gsrsearch": query[:300],
            "gsrlimit": MAX_RESULTS,
            "prop": "extracts|info",
            "inprop": "url",
            "exintro": 1,
            "explaintext": 1,
            "exlimit": MAX_RESULTS,
            "exchars": MAX_SNIPPET_CHARS,
        },
        headers=HEADERS,
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", [])  # no "query" means no matches
    pages.sort(key=lambda page: page.get("index", 0))
    return [SearchResult(p["title"], p["fullurl"], p.get("extract", "")) for p in pages]


# --- reading a page --------------------------------------------------------


def _check_public(url: str) -> None:
    """Refuse addresses on this computer or the local network."""
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise WebSearchError("This link cannot be opened.")
        port = parts.port or (443 if parts.scheme == "https" else 80)
        addresses = {info[4][0] for info in socket.getaddrinfo(parts.hostname, port)}
    except (OSError, ValueError) as exc:
        raise WebSearchError("The website could not be found.") from exc
    if not all(ipaddress.ip_address(address.split("%")[0]).is_global for address in addresses):
        raise WebSearchError("This link cannot be opened.")


class _TextExtractor(HTMLParser):
    """Collects the visible text of a page, without menus, scripts and footers."""

    SKIP = {"script", "style", "noscript", "template", "svg", "nav", "footer"}
    BLOCKS = {"p", "div", "br", "li", "tr", "table", "section", "article", "h1", "h2", "h3", "h4"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self.description = ""  # the page's own summary, from its <meta> tags
        self._skipping: list[str] = []
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "meta" and not self.description:
            values = dict(attrs)
            if "description" in (values.get("name"), (values.get("property") or "").removeprefix("og:")):
                self.description = (values.get("content") or "").strip()
        if tag == "title":
            self._in_title = True
        if tag in self.SKIP:
            self._skipping.append(tag)
        if tag in self.BLOCKS:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in self._skipping:  # also closes unclosed tags nested inside it
            while self._skipping.pop() != tag:
                pass

    def handle_data(self, data: str) -> None:
        if self._in_title and not self.title.strip():
            self.title = re.sub(r"\s+", " ", data).strip()
            return
        if not self._skipping:
            self.parts.append(re.sub(r"\s+", " ", data))  # in HTML a line break is a space


def _extract(source: str) -> tuple[str, str]:
    """The title and the visible text of an HTML page."""
    extractor = _TextExtractor()
    extractor.feed(source)
    extractor.close()
    lines = (re.sub(r"\s+", " ", line).strip() for line in "".join(extractor.parts).split("\n"))
    return extractor.title[:200], "\n".join(line for line in lines if line)


def html_to_text(source: str) -> str:
    return _extract(source)[1]


def read_page(url: str) -> str:
    """Download a web page and return its text, shortened to a sensible length."""
    return fetch_page(url)[1]


def _download(url: str) -> tuple[str, str]:
    """Download a public web page. Returns its content type and its source."""
    try:
        with httpx.Client(headers=HEADERS, timeout=TIMEOUT_SECONDS) as client:
            for _ in range(MAX_REDIRECTS + 1):
                _check_public(url)  # every redirect is checked too
                with client.stream("GET", url) as response:
                    if response.is_redirect:
                        url = urljoin(url, response.headers["location"])
                        continue
                    response.raise_for_status()
                    kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
                    if kind not in ("text/html", "application/xhtml+xml", "text/plain"):
                        raise WebSearchError("This link is not a readable web page.")
                    body = bytearray()
                    for block in response.iter_bytes():
                        body.extend(block)
                        if len(body) >= MAX_PAGE_BYTES:
                            break
                    encoding = response.charset_encoding or "utf-8"
                    break
            else:
                raise WebSearchError("This link redirects too many times.")
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise WebSearchError("The page could not be opened.") from exc

    try:
        text = body.decode(encoding, errors="replace")
    except LookupError:  # the site named an encoding that does not exist
        text = body.decode("utf-8", errors="replace")
    return kind, text


def page_description(url: str) -> str:
    """The summary a page gives of itself in its <meta> tags, or "" if it has none."""
    extractor = _TextExtractor()
    extractor.feed(_download(url)[1])
    return extractor.description


def fetch_page(url: str) -> tuple[str, str]:
    """Download a web page and return its title ("" if it has none) and its text."""
    kind, text = _download(url)
    title = ""
    if kind != "text/plain":
        title, text = _extract(text)
    if not text.strip():
        raise WebSearchError("No readable text was found on this page.")
    return title, text[:MAX_PAGE_CHARS]
