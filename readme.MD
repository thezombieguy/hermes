# Hermes

A lightweight local LLM routing proxy for AI coding tools.

Hermes sits between Claude Code (or any Anthropic-compatible tool) and your LLM backends. It classifies each incoming request and routes it to the right model automatically — local Ollama models for coding and mechanical tasks, real Anthropic for planning and complex reasoning.

No API key required for cloud routing. Max OAuth passes through untouched.

---

## How It Works

```
Claude Code
     │
     ▼
Hermes (localhost:4001)
     │
     ├── classify prompt → qwen2.5:7b (fast, local)
     │
     ├── local → qwen3-coder:30b (Ollama)
     └── cloud → Anthropic API (Max OAuth passthrough)
```

- **Local** (default): coding, refactoring, tests, docs, commits, debugging
- **Cloud**: planning, architecture, complex reasoning, design decisions

---

## Requirements

- Python 3.12+
- [Ollama](https://ollama.com) running locally or on a remote machine
- Claude Code or any tool that supports `ANTHROPIC_BASE_URL`

---

## Installation

**1. Clone the repo**

```bash
git clone https://github.com/yourname/hermes.git
cd hermes
```

**2. Create a virtual environment**

```bash
python3 -m venv ~/.hermes
source ~/.hermes/bin/activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Configure**

```bash
cp .env.example .env
```

Edit `.env`:

```env
OLLAMA_URL=http://localhost:11434   # or your remote Ollama server
PROXY_PORT=4001
CLASSIFIER_MODEL=qwen2.5:7b         # optional: override default classifier model
LOCAL_MODEL=qwen3-coder:30b         # optional: override default local model
```

**5. Pull the required Ollama models**

```bash
ollama pull qwen3-coder:30b    # main coding model
ollama pull qwen2.5:7b         # classifier + lightweight tasks
```

**6. Start Hermes**

```bash
python3 proxy.py
```

Verify it's running:

```bash
curl http://localhost:4001/health
```

---

## Connecting Claude Code

In any project where you want Hermes routing, create `.claude/settings.local.json`:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://localhost:4001"
  }
}
```

Projects without this file use your normal Claude Code auth directly — no routing, no proxy.

---

## Running at Login (macOS)

To have Hermes start automatically, create a launchd plist:

```bash
cat > ~/Library/LaunchAgents/ca.hermes.proxy.plist << 'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>ca.hermes.proxy</string>
    <key>ProgramArguments</key>
    <array>
        <string>/Users/YOUR_USERNAME/.hermes/bin/python3</string>
        <string>/path/to/hermes/proxy.py</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>/tmp/hermes.log</string>
    <key>StandardErrorPath</key>
    <string>/tmp/hermes.error.log</string>
</dict>
</plist>
EOF
```

Replace `YOUR_USERNAME` and `/path/to/hermes` with your actual values, then load it:

```bash
launchctl load ~/Library/LaunchAgents/ca.hermes.proxy.plist
```

Logs available at `/tmp/hermes.log`.

---

## Proxy Log Output

```
2026-06-27 10:06:02 INFO CLASSIFY: CLOUD | stream=True | prompt=how should I architect...
2026-06-27 10:06:02 INFO ROUTE CLOUD  | → Anthropic
2026-06-27 10:06:15 INFO CLASSIFY: LOCAL | stream=True | prompt=write a Laravel migration...
2026-06-27 10:06:15 INFO ROUTE LOCAL  | → ollama/qwen3-coder:30b
```

---

## Dashboard

Hermes records every request to a local SQLite database (`~/.hermes/metrics.db`) and serves a live
dashboard at:

```
http://localhost:4001/dashboard
```

The dashboard auto-refreshes every 2 seconds and shows:

- **Loaded models + VRAM** — pulled live from Ollama's `/api/ps` (degrades gracefully if Ollama is down)
- **Totals** — request counts (local vs cloud) and cumulative token usage
- **Recent requests** — the last 50 requests with route, model, timing, tokens, and throughput

For **local** (Ollama) requests, Hermes captures tokens in/out and tokens/sec by tapping the final
streaming chunk. For **cloud** (Anthropic) requests it records routing and timing only — request
bodies are never parsed or stored.

JSON is also available directly:

- `GET /api/metrics` — recent history + totals
- `GET /api/ps` — loaded-model passthrough

---

## Configuration Reference

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Ollama server URL |
| `PROXY_PORT` | `4001` | Port Hermes listens on |
| `CLASSIFIER_MODEL` | `qwen2.5:7b` | Local model used for task classification |
| `LOCAL_MODEL` | `qwen3-coder:30b` | Local model used for coding tasks |
| `METRICS_DB` | `~/.hermes/metrics.db` | SQLite database for request metrics |

---

## Params Stripped Before Forwarding

Hermes strips the following from all requests to prevent backend errors:

- `thinking`
- `interleaved_thinking`
- `output_config`
- `context_management`

These are Claude Code beta features that Ollama does not support.

---

## Requirements.txt

```
fastapi
uvicorn
httpx
```

---

## Licence

MIT
