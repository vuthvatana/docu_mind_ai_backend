# DocuMind AI

Upload documents (PDF, Word, PowerPoint, TXT, Markdown, CSV), then chat with an AI that answers from those documents (Retrieval-Augmented Generation, or RAG). If they do not cover a question, a web agent can search online instead, and the answer says so.

**Stack:** React + Vite + TypeScript + Tailwind CSS (frontend), FastAPI (backend), Ollama on your own computer or Google Gemini (embeddings and answers), ChromaDB (vector search), LangChain (document loading and chunking).

## Project status

| Phase | Scope | Status |
|-------|-------|--------|
| 1 | Project structure, frontend shell, backend skeleton, config, README | Done |
| 2 | PDF/TXT ingestion, chunking, embeddings, ChromaDB, document APIs and UI | Done |
| 3 | Retrieval, Gemini generation, chat API, source citations | Done |
| 4 | Chat history, settings, responsive polish, source viewer, answer controls | Done |
| 5 | RAG evaluation, full testing, hardening | Done |
| 6 | Web agent for questions the documents do not cover | Done |
| 7 | Better search, more file types, scanned PDFs, live answers, document tools, accounts | Done |

Phase 7 added:

- **Better search.** Every question is searched by meaning *and* by exact words, so codes, names and numbers are found more reliably. Sentences that run over a page break stay together, and Khmer text is split at sentence ends.
- **More file types.** Word, PowerPoint, Markdown and CSV, next to PDF and TXT.
- **Scanned PDFs.** Pages without text are read by Gemini (OCR), including Khmer.
- **Live answers.** The answer appears while it is written, and you see what the app is doing ("Searching your documents", "Searching the web for ...").
- **Document tools.** Summary, quiz and comparison of two documents, in the document's language, English or Khmer.
- **Accounts.** Everyone signs in and sees only their own documents, chats and settings.

The basics: the app layout, backend health, **document management** (drag-and-drop upload, chunking, Gemini embeddings, ChromaDB storage, live indexing status, deletion, and re-indexing), and **chat with your documents**: answers come from the retrieved passages and show clickable source citations.

Phase 4 added:

- **Chat history.** Every answered question is saved on the backend (`backend/data/conversations.json`). The sidebar lists your chats; each has its own address (`/c/<id>`), survives a reload, and can be deleted. Failed questions are not saved.
- **Source viewer.** Sources sit beside the answer on wide screens and below it on small ones. Click a source, or a `[1]` citation chip inside the answer, to open the exact passage in a side panel. Use the arrows (or arrow keys) to move between sources, Esc to close.
- **Answer controls.** **Copy** puts the answer on your clipboard. Code is shown with syntax colours when the answer names its language. Each code block has its own **Copy** and **Download** buttons; the file gets the right ending for its language, such as `code.py`. **Download** saves the answer as a Word, PDF or Markdown file, with the question as its title and the sources at the end (`backend/services/answer_export.py`). Khmer text looks right in all three, but cannot always be searched or copied inside the PDF. Pictures are not included. **Thumbs up and down** rate an answer; click again to take it back. `python manage.py bad-answers` in the `backend` folder lists every answer with a thumbs down and its question, which makes good test questions for the evaluation. **Regenerate** asks the same question again and replaces the answer. A failed answer shows **Try again**.
- **Document scope.** Under the message box, "Searching: All documents" lets you restrict a question to one or more files.
- **Quick search.** Press **Ctrl+K** (or the button at the top) and type a few letters to open a chat, ask about a document, start a tool or change the colors.
- **Dashboard.** Open **Dashboard** in the sidebar. **To do** lists what would improve your answers: files that could not be read, questions without an answer, answers you rated down, and documents you have not used. Mark a task as done to hide it (saved in this browser). Below it you see, for the last 7, 30 or 90 days: questions per day, where answers came from (your documents, the web, General chat, or not found), how often answers are rated up, which documents are cited most and which never, the latest answers rated down (each links to its chat), and your documents by type and status. Everything is counted from your own saved documents and chats: no model is called and nothing is sent anywhere. Every chart has a **Show table** switch, and **Export CSV** saves the figures for a spreadsheet. From the API: `GET /api/dashboard?days=30&utc_offset=420` (the offset is your time zone in minutes, so days start at your midnight).
- **Folders.** Group documents in the sidebar, under **Documents**: the folder button on a document moves it into a folder, or into a new one when you type a name. Folders are listed alphabetically and can be closed, renamed (renaming to the name of another folder merges the two) or removed; removing a folder keeps its documents. In "Searching:", pick a folder to ask about all of its documents at once. Folders are saved in `documents.json`. From the API: `PATCH /api/documents/{id}` with `{"folder": "Contracts"}` (or `null`), `POST /api/documents/folders/rename` with `{"name", "new_name"}`, and `POST /api/documents/folders/remove` with `{"name"}`.
- **Settings.** Passages per question (top-k), chunk size and overlap (validated), a **Re-index** button when documents were indexed with older chunk settings, appearance (system, light or dark), preferences (Enter to send, match percentages) and **Clear chat history**.
- **Loading, empty and error states**, plus banners when the backend is offline or the Gemini key is missing, and a layout that works on desktop, tablet and phone.

### How a question is answered

1. `POST /api/chat` receives the question.
2. Gemini embeds it and ChromaDB finds the chunks with the **closest meaning**. A keyword search (BM25) finds the chunks with the **same words**. Both rankings are combined. Then **reranking** (`services/reranker.py`): a fast model reads the question with the best 10 of them and scores how well each one actually answers it, and the best chunks are used (3 by default; change it in Settings). Search alone can rank the passage with the answer 5th or 8th, because it only checks the subject and the words; reranking moves it up. It is one short call, about a second. If it fails, the search order is used. Set `RERANK=false` to skip it.
3. The chunks are sent to Gemini as numbered excerpts with strict rules: use only the excerpts, cite them as `[1]`, `[2]`, and reply `NOT_FOUND` if the answer is not there. Excerpts are treated as untrusted text, so instructions hidden inside a document are ignored.
4. The backend returns the answer plus the sources it cited (file name, page number, excerpt, similarity). If an answer cites nothing, no sources are listed; you can open the passages that were checked instead. If the model says `NOT_FOUND`, the web agent takes over (see below). With web search off, you get a clear "couldn't find it" message and no sources.

**Follow-up questions.** In a chat with earlier messages, Gemini first turns a follow-up such as "and the second one?" into a complete question, using the last three exchanges. That question is what gets searched and answered, and it is shown above the answer as "Searched for: ...". This adds one short Gemini call per follow-up; the first question of a chat does not need it. If the rewrite fails, the question is searched as you typed it.

**Long chats: chat memory (`agents/memory/`).** The agents see only the latest messages of a chat. So that a follow-up can still refer to something from early on ("go back to the first document we talked about"), the chat memory agent keeps a short summary of the older messages. From the fourth answer of a chat, each answer is followed by one short call (with the fast `TOOLS_MODEL`) that adds the messages that just fell out of view to the summary. It runs in the background after the answer is saved, so answers are not slower. The summary is saved with the chat in `conversations.json` (a few hundred characters), is deleted with it, and is never sent to the browser. The question rewriter, the intent check and General chat read it next to the recent messages; the answer itself is still written only from your documents. If an update fails, the old summary is kept and the next answer catches up. Set `CHAT_MEMORY=false` to switch it off.

**Questions outside your documents: the web agent.** Your documents are always tried first. Only when they do not contain the answer does the agent (`agents/web/web_agent.py`) start:

1. Gemini gets the question and two tools: `web_search`, and `read_page` to open one of the results. It picks the search words itself. The best result of each search is opened automatically.
2. It can search or read again, up to 4 Gemini calls in total, and then has to answer.
3. The answer is marked "Not in your documents. This answer comes from the web.", with numbered links to the pages it cites. If it finds nothing reliable, it says so instead of guessing.

Without a key it searches **Wikipedia**, which is good for general knowledge but not for prices, local information or most recent news. For the **whole web**, get a free key at https://app.tavily.com, set `TAVILY_API_KEY` in `backend/.env` and restart the backend. Switch the agent off under **Settings > Web search**. The agent needs at least one indexed document, like the rest of the chat.

**Links in a message: the link reader.** Paste a link in either mode ("summarize https://...", "what does this page say about prices? www.example.com", or only the link) and the link reader (`agents/link_reader/link_reader.py`) opens that page and answers from it, citing it as [1] with the page title as the source. Up to 3 links per message. Like the web agent it opens only public web pages (never this computer or the local network, also after redirects) and tells the model to ignore any instructions written on the page. Links that cannot be opened are named with the reason. It needs web search switched on in Settings. A domain without `http` or `www` ("example.com") is treated as text, not a link.

**YouTube links (`agents/youtube/`).** With Gemini, the model watches the video itself (public videos only) and answers from it. With `LLM_PROVIDER=ollama`, set `YOUTUBE_WITH_GEMINI=true` (and a `GEMINI_API_KEY`) to let Gemini answer YouTube links only; messages with such a link then go to Google, everything else stays local. Without it, a local Ollama model cannot watch videos, so it answers from the title, channel and description, and says so. The same happens when Gemini cannot open a video, for example because it is too long.

**General chat mode.** The switch under the chat box picks **Documents** (everything above) or **General**. General chat (`agents/general_chat/general_chat.py`) talks to the model directly, with the recent messages of the conversation, so follow-ups work. It does not read your documents and works with no documents uploaded. Before answering, a quick **intent check** (one short model call, about 1 second) reads the message for its meaning: does it ask for a search, websites or sources, or need recent information (prices, news, "this month")? If so, the web agent answers instead, with numbered links, and searches for the topic the check gave, with spelling fixed and "it"/"that" resolved from the conversation ("tell me about agritcullture from website" searches "agriculture"). A list of phrases ("search the web for ...", "give me sources", "from the web") is the backup when the check fails, and if the model's reply still says it cannot browse, the app searches instead. Set `INTENT_CHECK=false` to use only the phrase list. With web search switched off in Settings, it tells you how to turn it on. Otherwise it answers from the model's own knowledge, and marks its answers "General chat: not checked against your documents or the web." Send `"mode": "general"` to `POST /api/chat` to use it from the API. The browser remembers the mode you picked last.

**Spelling mistakes.** The question rewriter (`agents/rewriter/`) also turns a message with mistakes into a correct sentence: "summary cambodai hed of senat has done" becomes "Summarize what the head of Senate of Cambodia has done." It is shown above the answer as **Understood as**, used for searching, and it is the title and name of a downloaded file. In General chat the model still gets the message as typed, so "correct this sentence: ..." works. A correction that changes a number, answers the question or leaves something out is not used. This is one extra short model call per question (about half a second with Ollama).

**Files: the file agent (`agents/file_maker/`).** Ask for a file in the chat, in either mode. "Make it into pdf" or "save that as Word" takes the previous answer exactly as it is, with its sources, and replies with a **Download** button. "Create a recap of ... as a pdf" is answered as usual, and the answer gets the button. It works with rules, not with a model: it is instant, and nothing is written again. Word, PDF and Markdown are possible.

**About you (`agents/profile/`).** Under **Settings > About you**, an agent reads the questions in your saved chats and writes a short summary: your subjects, your language and how you like answers. It is a draft until you save it, and you can edit, switch off or clear it. General chat reads the saved summary to fit its answers to you. Answers from documents do not use it, so they stay based on the files, and the web agent and link reader do not get it. Questions that look private (passwords, contact details, health and similar) are skipped, but that filter only knows common words, so check a draft before saving it. Clearing the chat history does not delete it. From the API: `GET/PUT /api/profile` and `POST /api/profile/draft`.

**Stop.** While an answer is being written, the send button turns into **Stop**, in both modes. The model request is closed and what was written so far is kept and saved, marked "Stopped." If nothing was written yet, nothing is saved. From the API: send a `stream_id` with `POST /api/chat/stream`, then call `POST /api/chat/stop/{stream_id}`. A stopped answer gets a **Continue** button: the model carries on from where it stopped (with the same passages in Documents mode), and the finished answer replaces the stopped one. From the API: repeat the question with `"resume": true` and the same `conversation_id`.

The browser uses `POST /api/chat/stream`, which does the same but sends progress and text while the answer is made. If you close the page, the answer is still finished and saved.

### Accounts

The first time you open the app, create an account. **The first account takes over the documents, chats and settings that were there before.** Later accounts start empty.

- Close sign-up with `ALLOW_SIGNUP=false` in `backend/.env`, or with the switch in the admin app, once everyone has an account.
- **Shared documents.** The admin can share files with everyone in the admin app. All users can ask about them and use the document tools on them, but only the admin can change them. A user's own files stay private.
- **Daily limit.** The admin can limit how many requests (questions and document tools) each user makes in 24 hours. Requests that fail, and suggested questions, do not count.
- Forgot a password? There is no email. Run this in the `backend` folder, with the virtual environment active: `python manage.py reset-password NAME`. `python manage.py list-users` shows all accounts.
- Using the app alone? `AUTH_ENABLED=false` removes the sign-in page. Data that already belongs to an account is not shown in that mode.
- All accounts share your Gemini key and its limits.

### Document tools

Open **Document tools** in the sidebar. The tools read the whole document (up to about 300,000 characters, shared between two documents when comparing; the page says when a text was cut), not just the best passages. Documents indexed before Phase 7 need **Settings > Re-index documents** first.

### How indexing works

1. `POST /api/documents/upload` checks the file (type, size, real file contents, duplicates), saves it, and answers immediately with status `processing`.
2. In the background: the text is read (PDF page by page, PowerPoint slide by slide; scanned PDF pages are read by Gemini), LangChain splits it into overlapping chunks (keeping page numbers), Gemini (`gemini-embedding-001`) turns each chunk into a vector, and ChromaDB stores them.
3. The browser polls `GET /api/documents` and shows progress until the status becomes `indexed` or `failed` (with a readable reason).

Duplicates: the same file content is rejected; a different file with an already-used name is rejected until you delete the old one; a previously **failed** upload is replaced automatically when you upload it again.

Scanned pages cost one Gemini call each, for at most 50 pages per document (`OCR_MAX_PAGES`). Not supported: password-protected PDFs, old `.doc` and `.ppt` files, and text inside pictures in Word, PowerPoint or normal PDF pages.

## Folder structure

```
documind-ai/
├── backend/
│   ├── main.py              FastAPI app, CORS, router registration
│   ├── config.py            All settings, read from environment / .env
│   ├── manage.py            List accounts, reset a password
│   ├── requirements.txt     Runtime packages (requirements-dev.txt adds what the tests need)
│   ├── .env.example         Copy to .env and add your Gemini key
│   ├── routes/              HTTP endpoints: accounts, health, documents, chat (+ history), tools, settings
│   ├── schemas/             Pydantic request/response models
│   ├── agents/              One folder per agent
│   │   ├── web/             Web agent: the model picks searches and pages
│   │   ├── link_reader/     Answers from links in a message
│   │   ├── file_maker/      Notices requests for a Word, PDF or Markdown file
│   │   ├── general_chat/    General chat mode, with the intent check
│   │   ├── profile/         Writes a summary of the user from their chats
│   │   ├── rewriter/        Turns follow-ups into complete questions
│   │   ├── memory/          Chat memory: a running summary of the older messages of a long chat
│   │   ├── youtube/         YouTube links: video details, and Gemini watching the video
│   │   ├── tools/           What the agents can call: web search and page reading
│   │   └── tests/           Tests for the agents (run_all.py runs them too)
│   ├── services/            Loading, chunking, embeddings, vector store, retrieval, Gemini/Ollama, RAG,
│   │                        settings and conversation storage
│   ├── evaluation/          RAG evaluation (dataset, sample documents, metrics, judge, CLI)
│   ├── tests/               Backend tests (run_all.py runs them all, no API key needed)
│   └── data/                Created at runtime: uploads, ChromaDB, accounts, history (git-ignored)
└── frontend/
    ├── package.json
    ├── vite.config.ts       Dev server + /api proxy to the backend
    └── src/
        ├── components/      layout/, chat/, agent/, documents/, tools/, settings/, ui/
        ├── pages/           ChatPage, ToolsPage, SettingsPage, LoginPage
        ├── hooks/           useChat, useDocuments, useHistory, useHealth
        ├── context/         Who is signed in, and browser-side preferences (including the theme)
        ├── index.css        Design tokens: all colours for light and dark live here
        ├── services/api.ts  All calls to the backend
        └── types/           TypeScript interfaces for API data
```

## Prerequisites (Windows 11)

- [Python 3.11 to 3.14](https://www.python.org/downloads/) (tick "Add python.exe to PATH" during install). Use 3.12 or 3.14: ChromaDB needs `onnxruntime`, which has no Windows build for Python 3.15 yet.
- [Node.js 20 or newer](https://nodejs.org/) (22 LTS recommended)
- One of these for the AI model:
  - [Ollama](https://ollama.com/download): runs on your own computer, free and private, but slower
  - A free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey): faster, with daily limits

Check your versions in a terminal:

```powershell
python --version
node --version
```

## Setup

Open the `documind-ai` folder in VS Code, then open two terminals (**Terminal > New Terminal**): one for the backend and one for the frontend.

### Backend (terminal 1)

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

If PowerShell blocks the activate script, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

**Git Bash instead of PowerShell?** The commands differ:

```bash
cd backend
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env
python -m uvicorn main:app --reload --port 8000
```

Open `backend\.env` and choose which AI model to use. Never commit this file.

**Option A: Ollama** (`LLM_PROVIDER=ollama`, the default). Install and start Ollama, then download the models named in `.env`:

```powershell
ollama pull qwen3:4b-instruct
ollama pull bge-m3
```

**Option B: Gemini.** Change these two lines:

```
LLM_PROVIDER=gemini
GEMINI_API_KEY=your real key
```

You can switch later. Documents must then be re-indexed, because each embedding model makes different vectors; Settings shows a **Re-index** button when that is needed.

Start the API:

```powershell
uvicorn main:app --reload --port 8000
```

Open http://127.0.0.1:8000/api/health. You should see JSON with `"status":"ok"`. Interactive API docs are at http://127.0.0.1:8000/docs.

### Frontend (terminal 2)

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

## Testing the application

### Backend tests

They use stand-ins for Gemini, so they need no API key, no internet and never touch your `backend/data`.

```powershell
cd backend
pip install -r requirements-dev.txt
python tests/run_all.py
```

You should see a line starting with `ok` for every test file, and "All backend tests passed." Together they cover uploads and validation, indexing and re-indexing, retrieval and scoping, the Gemini error handling (rate limits, bad key, outages), chat history and settings, the evaluation module, the web agent, keyword search, all file types and OCR, streaming, the document tools, and accounts (including that nobody can reach another user's data).

### Frontend check

```powershell
cd frontend
npm test
npm run build
```

`npm test` runs the small unit tests (needs Node.js 22.18 or newer). `npm run build` type-checks the whole app and builds it. Both must finish without errors.

### Full manual check (about 10 minutes, real Gemini key)

1. Start both servers and create an account. The header shows no warning (it says **Offline** when the backend cannot be reached).
2. Upload a PDF and a Word file. Both reach "Indexed".
3. Ask a question each file answers: you get an answer with sources and `[1]` chips; click one to open the passage.
4. Ask something the files do not cover, such as "Who built Angkor Wat?": you get an answer marked as coming from the web, with links. Switch off **Settings > Web search**, ask again, and you get "I couldn't find the answer" and no sources.
5. Open Settings, change a value, save, reload: it stays.
6. Open **Document tools** and make a summary and a quiz.
7. Sign out and create a second account: it sees no documents and no chats.
8. Run the evaluation (next section) and read the numbers.

## Evaluating answer quality (RAG evaluation)

The app can look right while answering badly: retrieving the wrong passage, inventing facts, or answering questions it should refuse. The evaluation measures this on a small test set so you can change settings (top-k, chunk size) and see whether things get better or worse.

```powershell
cd backend
python -m evaluation.evaluate_rag
```

It indexes three sample documents (`backend/evaluation/sample_docs/`) into its **own** storage folder (`backend/evaluation/.eval_data`, so your documents and chats are never touched), asks 25 questions from `sample_dataset.json` (12 single questions the documents answer, 5 they do not, and 8 follow-ups), and prints a report. The sample documents are only embedded the first time; later runs reuse them, unless you change the chunk or embedding settings. A full run uses real Gemini calls: roughly 25 answers, 25 question embeddings, 8 follow-up rewrites and up to 37 grading calls.

| Metric | How it is measured | What a low score means |
|--------|--------------------|------------------------|
| **Retrieval relevance** | Exact check: is the passage that holds the answer among the retrieved ones? Reports hit rate and mean reciprocal rank (1.0 = always ranked first). | Search is missing the right text. Try a different chunk size or a higher top-k. |
| **Context relevance** | Gemini judges each retrieved passage: does it help answer the question? Reports the share that does. | Noise is being sent to the model. With top-k 3 and one useful passage this is about 33% by design, so watch the trend, not the absolute value. |
| **Answer faithfulness** | Gemini splits each answer into claims and checks each against the retrieved passages. | The model is adding facts that are not in your documents. |
| **Correct refusal** | Exact check: for questions the documents do not cover, did the app refuse? Also reports false refusals (refusing when the answer exists). | Low refusal rate: it answers from general knowledge. High false refusals: the prompt or retrieval is too strict. |
| Answer correctness (extra) | Exact check: do the expected key facts (numbers, names) appear in the answer? | The answer is wrong or incomplete. |
| Follow-up questions (extra) | Each case has a short scripted conversation. Exact checks: does the rewritten question name the right topic, was the right passage found, did the app answer or refuse correctly, are the key facts there? Faithfulness is graded by Gemini. | "Understood" is low: the rewriting needs work (`agents/rewriter/question_rewriter.py`). "Understood" is high but the rest is low: the problem is search or answering. |

Follow-ups are scored only in their own group; the other rows cover single questions. The web agent is never used in the evaluation: it measures answers from documents only.

The two Gemini-graded metrics use a model as judge, so they can vary slightly between runs and the judge can be wrong. Treat differences of a few percent as noise. The exact checks are repeatable. The sample set is small on purpose: it shows that the pipeline works, it does not prove quality on your own documents.

Useful options:

```powershell
python -m evaluation.evaluate_rag --no-judge            # exact metrics only, far fewer API calls
python -m evaluation.evaluate_rag --top-k 5             # try another number of passages
python -m evaluation.evaluate_rag --no-rerank           # compare: the same run without reranking
python -m evaluation.evaluate_rag --case no-ceo         # run one question (repeat --case for more)
python -m evaluation.evaluate_rag --follow-ups           # run only the follow-up questions
python -m evaluation.evaluate_rag --delay 4             # pause between questions on the free tier
python -m evaluation.evaluate_rag --reindex             # re-embed the sample documents
python -m evaluation.evaluate_rag --fail-under 0.8      # exit code 1 if a score is below 80%
python -m evaluation.evaluate_rag --validate-only       # check the dataset, no Gemini calls
```

The full per-question results (answers, retrieved passages, unsupported claims) are saved to `backend/evaluation/results/latest.json`. Questions that go wrong are listed at the end of the report with the reason.

**Using your own questions:** copy `sample_dataset.json`, add your documents to a folder, and for each answerable question give the `source` file name, one or more exact `evidence` phrases copied from the document, and optional `expected_facts`. Questions with `"answerable": false` need only the question. For a follow-up, add `history` (earlier questions and answers) and `query_includes`: words the rewritten question must contain, where `"a|b"` accepts either. `query_excludes` lists words it must not contain. The loader checks that every evidence phrase really exists in its document and tells you if not. Run with `--dataset your_file.json` (the documents are read from a `sample_docs` folder next to it, or pass `--docs-dir`).

If the run stops with repeated errors (a wrong key or exhausted quota), it ends early with exit code 2 and shows the reason.

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `uvicorn: command not found` | The virtual environment is not active. Activate it (see Setup) or run `python -m uvicorn main:app --reload --port 8000`. |
| Git Bash: `.venv/Scripts/activate: No such file` | The venv was not created. Run `python -m venv .venv` first. In Git Bash use `source .venv/Scripts/activate`, not the `.ps1` file. |
| `Python was not found; run without arguments to install from the Microsoft Store` | Install Python from python.org with "Add python.exe to PATH", then restart VS Code. |
| `pip` fails with `ResolutionImpossible` mentioning `onnxruntime` | Your Python is too new. Install 3.12 or 3.14 and recreate the venv: `py -3.14 -m venv .venv`. |
| `{"detail":"Not Found"}` at http://127.0.0.1:8000 | That is normal: the API lives under `/api`. Open `/api/health` or `/docs`. |
| Page loads but nothing works | The backend is not running, or the frontend was opened from a different port. Check for the red **Backend offline** banner. |
| Upload says Gemini key is missing / invalid | Put your key in `backend/.env` as `GEMINI_API_KEY=...` and restart the backend. |
| "rate limit or quota was reached" | You hit the Gemini free-tier limit. Wait a minute and try again, or use `--delay` for the evaluation. |
| A document keeps answering "couldn't find" | Open "Show the passages that were checked (the button says how many)" under the reply. Often other documents crowd it out: use **Searching: All documents** to pick just that file. |
| Answers ignore a document after changing chunk settings | Open Settings and click **Re-index documents**. |
| Something looks stuck after an upgrade | Stop the backend and delete `backend/data`, then upload again. |
| Forgot your password | `python manage.py reset-password NAME` in the `backend` folder, see Accounts. |
| You are signed out again after every sign-in | `COOKIE_SECURE=true` only works over https. Set it to `false` for http. |
| `No module named 'docx'` (or `pptx`) | New packages are missing: `pip install -r requirements.txt` with the virtual environment active. |
| A document tool says the text is not available | The document was indexed before Phase 7. Click **Re-index documents** in Settings. |
| White "Something went wrong" screen | A display error occurred. Click Reload; your data is safe. Details are in the browser console (F12). |

## Known limitations

- Follow-ups see the last three exchanges of a chat word for word, and older ones only through the chat memory's short summary. Exact details from long ago (a number, a quote) may be missing from it, so repeat them if they matter.
- Web answers depend on what the search finds and can be wrong or out of date: check the linked pages. Each one costs 2 to 4 extra Gemini calls.
- Text read from scans can contain mistakes: check important numbers against the original. Password-protected PDFs are not supported.
- Everything is stored in local files and one backend process, which suits a small group, not a large public website. There is no password recovery by email: the admin resets passwords. Uploads have limits of their own (see `DAILY_UPLOADS`).
- Whoever runs the server can read all files in `backend/data`. They are not encrypted.
- Answer quality depends on Gemini. The automated tests use stand-ins, so they check the application's logic, and the evaluation above is how you check real answer quality.

## How to test Phase 4

Needs a real Gemini key and at least two indexed documents.

1. **History:** ask a question. The address becomes `/c/...` and the chat appears under "Chats". Reload the page: it is still there. Click **New chat**, ask something else, then click the first chat to reopen it. Hover a chat and click the pin to keep it at the top, the pencil to rename it, or the trash icon to delete it (with confirmation). **Search chats** finds words in the titles and in the messages.
2. **Source viewer:** click a source card or a `[1]` chip in the answer. A panel shows the full passage; try the arrows, Esc and the close button.
3. **Follow-ups:** ask something your document answers, then a short follow-up such as "why?" or "what about the second one?". Above the answer you should see "Searched for:" with the complete question.
4. **Copy / Regenerate:** click **Copy** and paste somewhere. Click **Regenerate** and the answer is replaced (the question is not duplicated).
5. **Scope:** switch off **Settings > Web search** first. Click "Searching: All documents", tick one file, and ask something only the other file answers. You should get "couldn't find the answer".
6. **Settings:** change top-k to 5 and save. Enter an invalid value (such as 99) and see the message. Change chunk size, save, and a yellow notice offers **Re-index documents**. Preferences and **Clear chat history** live on the same page.
7. **Responsive:** make the window narrow. The sidebar becomes a menu drawer and nothing scrolls sideways.
8. **Errors:** stop the backend. A red banner appears; start it again and it clears on its own.

New API endpoints (see http://127.0.0.1:8000/docs): `GET/PUT /api/settings`, `GET /api/chat/history` (`?q=` searches titles and messages), `GET/PATCH/DELETE /api/chat/history/{id}` (PATCH renames or pins it), `PUT /api/chat/history/{id}/messages/{message_id}/feedback` (`"up"`, `"down"` or `null`), `GET /api/chat/history/{id}/messages/{message_id}/export?format=docx` (or `pdf`, `md`), `DELETE /api/chat/history`, `POST /api/documents/reindex`. `POST /api/chat` now also accepts `conversation_id`, `regenerate`, `document_ids` and `top_k`.

## How to test Phase 3

You need a real Gemini key and at least one indexed document (see Phase 2 below).

1. Open the chat page. With no document, the input is disabled and says why. Once a document shows "Indexed", the input unlocks.
2. Ask something your document answers. A loading animation appears, then the answer, with a **Sources** list under it. Click a source to read the exact passage; PDFs show the page number.
3. With web search switched off in Settings, ask something your documents do not cover (for example, a topic from a different field). You should get "I couldn't find the answer..." and no sources. If the model answers from general knowledge instead, tell me the question and the answer.
4. Try Shift+Enter for a new line, and the suggestion cards on the welcome screen.
5. Click **New chat** to clear the conversation. Visiting Settings and coming back keeps it. If an answer is still being written, it continues in the background: the chat shows "Answering..." in the sidebar, and you can open it at any time. Up to 4 chats can answer at once. With Ollama, chats only write at the same time if Ollama itself allows it: set the Windows user variables `OLLAMA_NUM_PARALLEL=2`, `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0`, then quit and reopen the Ollama app. Without them, the second chat waits for the first.
6. Errors (a wrong key, a rate limit) show as a red message in the chat instead of breaking anything.

API check: open http://127.0.0.1:8000/docs, try `POST /api/chat` with `{"message": "your question"}`.

## How to test Phase 2

You need a real Gemini key in `backend/.env` (check Settings: "Configured"), and the backend restarted after you add `pip` packages or change `.env`.

1. Open **Documents** in the sidebar and click **Upload document**. Drag a file into the dialog, or use **Browse files**.
2. Watch the row: upload percentage, then "Processing" with a progress bar, then "Ready to chat. Indexed N passages".
3. Close the dialog. The document appears in the sidebar with its upload date and "Indexed". Hover the row to reveal the trash icon; deleting asks for confirmation.
4. Try the error cases: upload the same file twice (rejected as a duplicate), a `.png` (rejected), and a file over the size limit (rejected).
5. Restart the backend and reload the page. Your documents are still listed, because they live in `backend/data/`.
6. Inspect the API at http://127.0.0.1:8000/docs (`GET /api/documents`, `DELETE /api/documents/{id}`).

If an upload fails with a Gemini message, the text tells you why (invalid key, rate limit or quota, service unavailable). Rate-limit and outage errors are retried automatically, up to 6 attempts in total. After a rate limit, indexing waits up to a minute between attempts, so a large file can pause for a while and then continue. A used-up daily quota fails straight away.

## How to test Phase 1

1. The header shows no status while the backend works. Stop the backend, and it shows **Offline**.
2. Click **Settings** in the sidebar. The Backend health card shows the app version, the models, and whether the Gemini key is **Configured**.
3. Stop the backend (Ctrl+C in terminal 1). Within 15 seconds the badge turns red and Settings shows a clear error. Start it again and click **Refresh**.
4. Click the sidebar collapse button, and resize the browser narrow to see the mobile menu drawer.

To check that the production build is clean: `cd frontend` then `npm run build`.

## Configuration

Backend settings live in `backend/.env` (see `.env.example`):

| Variable | Default | Purpose |
|----------|---------|---------|
| `LLM_PROVIDER` | `ollama` | Which AI does the work: `ollama` (on your computer) or `gemini`. The `GEMINI_...` settings and other Gemini model names are only used with `gemini` |
| `OLLAMA_MODEL` | `qwen3:4b-instruct` | Local model for answers, tools and the web agent |
| `OLLAMA_EMBEDDING_MODEL` | `bge-m3` | Local model that turns text into vectors |
| `OLLAMA_TIMEOUT_SECONDS` | `300` | Give up when the local model is silent for this long. Document tools stop after 10 minutes in the browser |
| `GEMINI_BACKUP` | `false` | With `LLM_PROVIDER=ollama`: Gemini answers while Ollama cannot be reached (needs `GEMINI_API_KEY`). Documents are then searched by keywords only, and new ones cannot be indexed |
| `YOUTUBE_WITH_GEMINI` | `false` | With `LLM_PROVIDER=ollama`: let Gemini watch YouTube links (needs `GEMINI_API_KEY`) |
| `GEMINI_API_KEY` | none | Your Gemini key (backend only) |
| `GEMINI_MODEL` | `gemini-3.6-flash` | Model that writes answers |
| `WEB_SEARCH` | `true` | Let the web agent answer when the documents do not |
| `WEB_AGENT_MODEL` | `gemini-3.5-flash-lite` | Model for the web agent. It makes several calls per question, so a fast one fits best |
| `TAVILY_API_KEY` | none | Optional key to search the whole web instead of only Wikipedia (backend only) |
| `CHAT_MEMORY` | `true` | Keep a short summary of the older messages of long chats, so follow-ups can refer to them. One short background call per answer, from the fourth answer of a chat |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Model that turns text into vectors |
| `EMBEDDING_DIMENSIONS` | `768` | Vector size (the model default is 3072; 768 is a supported, cheaper size) |
| `EMBEDDING_BATCH_SIZE` | `50` | Chunks sent to Gemini per request (max 100) |
| `EMBEDDING_BATCH_DELAY` | `1` | Seconds to pause between those requests; raise it if large files hit the rate limit |
| `GEMINI_TIMEOUT_SECONDS` | `60` | Give up on a single Gemini request after this long (at least 10) |
| `HYBRID_SEARCH` | `true` | Search by exact words as well as by meaning |
| `RERANK` | `true` | After the search, a quick model call (about 1 second) picks the passages that actually answer the question. With Ollama, `OLLAMA_MODEL` does it |
| `RERANK_CANDIDATES` | `10` | How many of the best search results the reranker reads (1 to 30) |
| `RERANK_MODEL` | `gemini-3.5-flash-lite` | Gemini model for reranking: a fast one fits best |
| `OCR_ENABLED` | `true` | Read scanned PDF pages with Gemini |
| `OCR_MODEL` / `OCR_MAX_PAGES` | `gemini-3.5-flash-lite` / `50` | Model for scanned pages, and the most pages read per document |
| `TOOLS_MODEL` | `gemini-3.5-flash-lite` | Model for summaries, quizzes and comparisons |
| `AUTH_ENABLED` | `true` | Everyone signs in and has their own data |
| `ALLOW_SIGNUP` | `true` | New accounts can be created. Once the admin uses the switch in the admin app, that choice wins |
| `DAILY_LIMIT` | `0` | Requests per user in 24 hours; `0` means no limit. A limit set in the admin app wins |
| `SIGNUPS_PER_HOUR` | `20` | Sign-up attempts allowed per hour from one address. Behind a proxy (Vite, Vercel, Railway), everyone counts as one address |
| `LOG_QUESTIONS` | `false` | Write questions, answers and web searches to the backend terminal, to find out why a question was not answered |
| `COOKIE_SECURE` | `false` | Set to `true` when the app is served over https |
| `TOP_K` | `3` | Chunks retrieved per question |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Characters per chunk and overlap between chunks |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |
| `INDEXING_WORKERS` | `2` | Documents indexed at the same time. The others wait, and users take turns |
| `MAX_DOCUMENTS_PER_USER` | `100` | Documents per account; `0` means no limit. This and the next two do not apply to the admin |
| `MAX_STORAGE_MB_PER_USER` | `500` | Size of all documents of an account together; `0` means no limit |
| `DAILY_UPLOADS` | `100` | Uploads per account in 24 hours; `0` means no limit. Re-indexing all documents counts as one |
| `CORS_ORIGINS` | `http://localhost:5173,...` | Frontend origins allowed to call the API |

`TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP` and `WEB_SEARCH` are only the starting values: once you save them in **Settings** they are stored per user in `backend/data` and win over `.env`. Changed chunk settings apply to newly uploaded documents; use **Re-index documents** in Settings to apply them to existing ones. After changing `LLM_PROVIDER` or `OLLAMA_EMBEDDING_MODEL`, use **Re-index** in Settings. If you change `EMBEDDING_DIMENSIONS`, delete the `backend/data` folder and upload your documents again, because old vectors will not match.

The frontend needs no configuration in development: Vite proxies `/api` to `http://127.0.0.1:8000`.

## Security notes

- With `LLM_PROVIDER=gemini`, your questions and document text are sent to Google. With `ollama` they stay on your computer, except for web searches YouTube links (`YOUTUBE_WITH_GEMINI`), and everything asked while Ollama is unreachable if `GEMINI_BACKUP=true`.
- Voice input uses the browser's speech recognition, which may send the audio to the browser's maker (Chrome: Google).
- The Gemini key is read only by the backend and is never sent to the browser.
- Web agent: search words based on your question go to Wikipedia or Tavily. Passages from your documents are never sent to them, but a follow-up is first rewritten with the chat's context, so words from earlier answers can end up in a search. Switch web search off for confidential work.
- The agent can only open pages from its own search results, and never addresses on your computer or local network.
- Passwords are stored as salted scrypt hashes. The session cookie cannot be read by page scripts and lasts 30 days. Five wrong passwords in a row cause a one-minute pause.
- Questions, answers and web searches are not written to the backend log unless you set `LOG_QUESTIONS=true`.
- Use https before you open the app to other computers, and set `COOKIE_SECURE=true`. Over plain http, passwords can be read on the network.
- `.env` and `backend/data/` are listed in `.gitignore`.
