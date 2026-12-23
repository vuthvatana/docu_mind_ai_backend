"""The YouTube agent: Gemini watches linked videos; otherwise their details are used.
Needs no internet or API key: Gemini, Ollama and YouTube are replaced by stand-ins."""
import json, os, re, sys, tempfile, types as pytypes

tmp = tempfile.mkdtemp()
os.environ.update(CHAT_MEMORY="false", RERANK="false", DATA_DIR=tmp, LLM_PROVIDER="gemini", GEMINI_MODEL="gemini-3.6-flash", YOUTUBE_WITH_GEMINI="false", GEMINI_API_KEY="fake-key-for-test", AUTH_ENABLED="false", WEB_SEARCH="true")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fastapi.testclient import TestClient
import agents.link_reader.link_reader as lr, agents.general_chat.general_chat as gchat, services.gemini_client as gc
from agents.tools import web_search
from agents.youtube import video_agent as va, video_info as vi
from main import app

gc.BASE_DELAY_SECONDS = 0
ok = lambda name, cond: print(("PASS " if cond else "FAIL ") + name) or (cond or sys.exit(1))


class FakeModels:
    reply, calls = "The page says hello [1].", []
    def generate_content(self, **kwargs):
        if getattr(kwargs.get("config"), "response_schema", None) is not None:  # intent check
            return pytypes.SimpleNamespace(text='{"needs_web": false, "search_query": ""}')
        self.calls.append(kwargs)
        return pytypes.SimpleNamespace(text=self.reply)
    def generate_content_stream(self, **kwargs):
        self.calls.append(kwargs)
        return [pytypes.SimpleNamespace(text=piece) for piece in re.findall(r"\S+\s*", self.reply)]


models = FakeModels()
lr.get_client = va.get_client = gchat.get_client = lambda: pytypes.SimpleNamespace(models=models)
client = TestClient(app)

import httpx
from config import settings
from services import ollama_client
from services.errors import GenerationError
VIDEO = "https://www.youtube.com/watch?v=abcdefghijk"
same = ["https://youtu.be/abcdefghijk?si=x", "https://m.youtube.com/watch?t=5&v=abcdefghijk", "https://www.youtube.com/shorts/abcdefghijk", "https://youtube.com/live/abcdefghijk"]
ok("every kind of YouTube video link is recognised", all(vi.youtube_url(u) == VIDEO for u in same))
ok("other links are not videos", not any(map(vi.youtube_url, ["https://www.youtube.com/@channel", "https://youtube.com.evil.com/watch?v=abcdefghijk", "https://example.com/watch?v=abcdefghijk", "https://www.youtube.com/"])))
ok("YouTube links work without https://", lr.find_links("see youtu.be/abcdefghijk and www.youtube.com/watch?v=abcdefghijk") == ["https://youtu.be/abcdefghijk", VIDEO])

real_get, real_download = httpx.get, web_search._download
def oembed(code, body=None):
    httpx.get = lambda url, **kw: httpx.Response(code, json=body or {}, request=httpx.Request("GET", url))
page = '<meta name="description" content="How to grow rice &amp; corn."><script>x</script>'
web_search._download = lambda url: ("text/html", page)
oembed(200, {"title": "Farming 101", "author_name": "Farm TV"})
ok("title, channel and description are read", vi.fetch_video(VIDEO) == ("Farming 101", "Video title: Farming 101\nChannel: Farm TV\nDescription: How to grow rice & corn."))
page = '<meta name="description" content="Enjoy the videos and music you love, upload...">'
ok("YouTube's slogan is not taken for a description", "Description" not in vi.fetch_video(VIDEO)[1])
oembed(404)
r = client.post("/api/chat", json={"message": VIDEO, "mode": "general"}).json()
ok("a private or missing video: says why", not r["answered"] and "private, restricted" in r["answer"])
oembed(200, {"title": "Farming 101", "author_name": "Farm TV"})

models.reply = "It is about farming [1]."
r = client.post("/api/chat", json={"message": "https://youtu.be/abcdefghijk", "mode": "documents"}).json()
sent = models.calls[-1]["contents"]
ok("Gemini gets the video itself", sent.parts[0].file_data.file_uri == VIDEO and va.DEFAULT_REQUEST in sent.parts[1].text)
ok("a watched video is answered and cited, without a note", r["answer"] == models.reply and r["web_sources"][0]["title"] == "Farming 101")

real_stream = models.generate_content_stream
def cannot_watch(**kwargs):
    if isinstance(kwargs["contents"], str):  # the second try, with only the details
        yield from real_stream(**kwargs)
        return
    yield pytypes.SimpleNamespace(text="Half an ans")
    raise GenerationError("too long")
models.generate_content_stream = cannot_watch
with client.stream("POST", "/api/chat/stream", json={"message": VIDEO, "mode": "general"}) as st:
    events = [json.loads(line) for line in st.iter_lines() if line.strip()]
text = ""
for e in events:
    text = (e.get("text") or "") if e["type"] == "reset" else text + e["text"] if e["type"] == "delta" else text
ok("Gemini cannot watch it: falls back to the details and says so", text == events[-1]["response"]["answer"] == models.reply + va.DETAILS_ONLY_NOTE)
models.generate_content_stream = real_stream

prompts, real_chat = [], ollama_client.chat
def local_chat(messages, *args, **kwargs):
    prompts.append(messages[-1]["content"])
    return {"content": "Probably farming [1]."}
ollama_client.chat, settings.llm_provider = local_chat, "ollama"
r = lr.answer_from_links(VIDEO)
ok("a local model gets the details, and the answer says it did not watch", "Channel: Farm TV" in prompts[-1] and r.answer == "Probably farming [1]." + va.DETAILS_ONLY_NOTE)
settings.youtube_with_gemini = True
asked, calls = len(prompts), len(models.calls)
r = client.post("/api/chat", json={"message": VIDEO, "mode": "general"}).json()
ok("YOUTUBE_WITH_GEMINI: Gemini watches the video although Ollama is used", len(prompts) == asked and len(models.calls) == calls + 1 and r["answer"] == models.reply and r["model"] == settings.web_agent_model)
web_search.fetch_page = lambda url: ("Page A", "Alpha text.")
lr.answer_from_links("https://example.com/a")
ok("YOUTUBE_WITH_GEMINI: other links stay with the local model", len(prompts) == asked + 1 and len(models.calls) == calls + 1)
key, settings.gemini_api_key = settings.gemini_api_key, ""
r = lr.answer_from_links(VIDEO)
ok("YOUTUBE_WITH_GEMINI without a key: the local model answers from the details", len(models.calls) == calls + 1 and r.answer.endswith(va.DETAILS_ONLY_NOTE))
settings.gemini_api_key, settings.youtube_with_gemini = key, False
ollama_client.chat, settings.llm_provider = real_chat, "gemini"
httpx.get, web_search._download = real_get, real_download

print("\nAll YouTube tests passed.")
