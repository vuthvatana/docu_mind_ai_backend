"""Model-driven steps that work on the user's question before or instead of the documents.
Each one has its own folder:

- web/: a real agent. The model decides which tools (agents/tools) to call, in a loop,
  until it can answer.
- link_reader/: answers a message with links from those pages. The user chose the pages,
  so the code opens them and the model answers in one call; there is no tool loop.
- youtube/: lets Gemini watch linked YouTube videos (called by the link reader).
- general_chat/: general chat mode, with an intent check that decides when to use the web.
- profile/: writes a summary of the user from their questions, which the chat then reads.
- rewriter/: a single model call that turns a follow-up into a complete question.

The rest of the backend (services/) runs fixed steps that the code decides."""
