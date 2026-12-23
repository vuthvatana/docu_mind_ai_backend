FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

# Only used when TS_AUTHKEY is set (see start.sh)
COPY --from=docker.io/tailscale/tailscale:stable /usr/local/bin/tailscaled /usr/local/bin/tailscale /usr/local/bin/

COPY . .

# Safe defaults for a public server. Variables set on the host override them.
# GEMINI_API_KEY is a secret: set it on the host, never here.
ENV LLM_PROVIDER=gemini \
    AUTH_ENABLED=true \
    COOKIE_SECURE=true \
    DATA_DIR=/app/data

EXPOSE 8000

# One worker only: accounts, chats and ChromaDB are files used by a single process.
CMD ["sh", "/app/start.sh"]
