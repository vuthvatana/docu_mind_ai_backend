"""The YouTube agent: answers messages that contain YouTube links.

- video_info: recognises YouTube links, and looks up a video's title, channel and description.
- video_agent: lets Gemini watch the video itself and answer from it.

The link reader (agents/link_reader/link_reader.py) calls these when a link points to a YouTube video."""
