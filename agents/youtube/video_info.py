"""YouTube links: recognise them, and look up what a video is called and about."""

import re
from urllib.parse import parse_qs, urlsplit

import httpx

from agents.tools import web_search
from agents.tools.web_search import WebSearchError

_VIDEO_ID = re.compile(r"[\w-]{11}", re.ASCII)
# YouTube's own slogan: it stands in for the description when a video page is not shown.
_YOUTUBE_SLOGAN = "Enjoy the videos and music you love"


def youtube_url(url: str) -> str | None:
    """The plain address of a YouTube video, or None if the link is not one."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return None
    path = parts.path.strip("/").split("/")
    video = ""
    if host in ("youtu.be", "www.youtu.be"):
        video = path[0]
    elif host in ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"):
        if path[0] == "watch":
            video = parse_qs(parts.query).get("v", [""])[0]
        elif path[0] in ("shorts", "live", "embed") and len(path) > 1:
            video = path[1]
    return f"https://www.youtube.com/watch?v={video}" if _VIDEO_ID.fullmatch(video) else None


def fetch_video(url: str) -> tuple[str, str]:
    """The title of a YouTube video, and its details (title, channel, description) as text.

    A video page is built by scripts, so it has no useful visible text. The title and channel
    come from YouTube's public oEmbed service; the description from the page's <meta> tags.
    """
    try:
        response = httpx.get(
            "https://www.youtube.com/oembed",
            params={"url": url, "format": "json"},
            headers=web_search.HEADERS,
            timeout=web_search.TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        found = response.json()
        title, channel = str(found["title"]), str(found.get("author_name") or "")
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code in (400, 401, 403, 404):
            raise WebSearchError("This video is private, restricted or does not exist.") from exc
        raise WebSearchError("YouTube returned an error.") from exc
    except httpx.HTTPError as exc:
        raise WebSearchError("YouTube could not be reached.") from exc
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise WebSearchError("YouTube sent an unexpected reply.") from exc

    lines = [f"Video title: {title}"]
    if channel:
        lines.append(f"Channel: {channel}")
    try:
        description = web_search.page_description(url)
        if description and not description.startswith(_YOUTUBE_SLOGAN):
            lines.append(f"Description: {description}")
    except WebSearchError:
        pass  # the title and channel are still useful
    return title[:200], "\n".join(lines)
