#!/bin/sh
# Starts the backend. With TS_AUTHKEY set, it first joins your Tailscale network, so that
# LLM_PROVIDER=ollama can use an Ollama on your own computer (OLLAMA_URL=http://100.x.y.z:11434).
# Only calls to Ollama go through Tailscale. Its login is kept on the volume, so the key is
# used once.

if [ -n "$TS_AUTHKEY" ]; then
    SOCKET=/tmp/tailscaled.sock
    STATE_DIR="${DATA_DIR:-/app/data}/tailscale"
    mkdir -p "$STATE_DIR"
    tailscaled --tun=userspace-networking --statedir="$STATE_DIR" --socket="$SOCKET" \
        --outbound-http-proxy-listen=localhost:1055 &
    sleep 2
    if tailscale --socket="$SOCKET" up --auth-key="$TS_AUTHKEY" \
        --hostname="${TS_HOSTNAME:-documind-railway}" --timeout=40s; then
        echo "Tailscale: connected"
    else
        echo "Tailscale: could not connect. The app starts, but cannot reach Ollama." >&2
    fi
    export OLLAMA_PROXY=http://localhost:1055
    unset TS_AUTHKEY
fi

exec uvicorn main:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1
