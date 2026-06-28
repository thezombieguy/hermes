# Hermes

A lightweight local LLM routing proxy. Sits between AI coding tools (Claude Code, etc.) and LLM backends. Classifies incoming requests and routes them to the appropriate model — local Ollama models for coding and mechanical tasks, Anthropic passthrough for planning and complex reasoning.

## Project Structure

```
hermes/
  proxy.py          # Main proxy server
  .env              # Local config (gitignored)
  .env.example      # Config template
  requirements.txt  # Python dependencies
  README.md
```

## Stack

- Python 3.12+
- FastAPI — async HTTP server
- httpx — async HTTP client for upstream requests
- uvicorn — ASGI server

## How It Works

1. Claude Code (or any tool) points its base URL at `http://localhost:4001`
2. Every `/v1/messages` request hits the proxy
3. The classifier sends the prompt to a fast local model (qwen2.5:7b via Ollama) and gets back `local` or `cloud`
4. `local` → strips unsupported params, forwards to Ollama (qwen3-coder:30b)
5. `cloud` → strips unsupported params, forwards to Anthropic with original auth headers untouched
6. `/v1/messages/count_tokens` returns a stub response to prevent Claude Code hangs

## Routing Logic

- **Local** (default): coding, refactoring, tests, documentation, commits, debugging, file operations
- **Cloud**: planning, architecture decisions, complex multi-step reasoning, design tradeoffs

When the classifier fails, requests default to local.

## Config (.env)

```env
OLLAMA_URL=http://100.118.77.40:11434   # Ollama server (local or remote)
PROXY_PORT=4001                          # Port this proxy listens on
```

## Running

```bash
python3 -m venv ~/.hermes
source ~/.hermes/bin/activate
pip install -r requirements.txt
python3 proxy.py
```

## Connecting Claude Code

In any project's `.claude/settings.local.json`:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:4001"
  }
}
```

No API key required. Max OAuth passes through untouched for cloud-routed requests.

## Coding Conventions

- **Python 3.12+** — use modern syntax, type hints on all function signatures
- **Async throughout** — all I/O must be async, no blocking calls
- **Single file for now** — keep proxy.py as one file until complexity demands splitting
- **Explicit over implicit** — clear variable names, no clever one-liners that obscure intent
- **Error handling** — all external calls (Ollama, Anthropic) wrapped in try/except, fail gracefully
- **Logging** — use the `logging` module, not print statements. INFO for routing decisions, WARNING for failures
- **No global mutable state** — config loaded once at startup, no runtime mutation
- **Environment variables** — all config via env vars or .env file, nothing hardcoded except defaults
- **Dependencies** — keep requirements.txt minimal, no dependency for something the stdlib handles

## What NOT to Do

- Never log request bodies in full — they may contain sensitive code or data
- Never hardcode API keys, URLs, or model names outside of the defaults at the top of the file
- Never add synchronous blocking I/O in async functions
- Never silently swallow exceptions — log them at minimum
- Never add dependencies without a clear reason

