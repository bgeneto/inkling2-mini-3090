#!/usr/bin/env bash
# One chat completion against a running server. Run on the host, from the repo root.
set -euo pipefail
PORT=${PORT:-8001}
HOST=${HOST:-127.0.0.1}
MODEL=${SERVED_NAME:-inkling-2-mini}
KEY=${VLLM_API_KEY:-}
if [ -z "$KEY" ] && [ -f data/state/api-key ]; then
  KEY=$(tr -d '[:space:]' < data/state/api-key)
fi
auth=()
if [ -n "$KEY" ]; then auth=(-H "Authorization: Bearer $KEY"); fi

curl -fsS "http://${HOST}:${PORT}/v1/models" "${auth[@]}"
echo
curl -fsS "http://${HOST}:${PORT}/v1/chat/completions" "${auth[@]}" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the single word pong.\"}],\"max_tokens\":32,\"temperature\":0,\"reasoning_effort\":\"low\"}"
echo
