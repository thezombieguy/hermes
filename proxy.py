#!/usr/bin/env python3
"""
LLM Router Proxy
Runs locally on your dev machine.
- Uses a local classifier (qwen2.5:7b) to decide routing
- Planning/complex/architecture → Anthropic passthrough (real Opus)
- Everything else → qwen3-coder:30b (Ollama)

Config: .env file in the same directory as this script.
Usage: python3 proxy.py
Point Claude Code at it: export ANTHROPIC_BASE_URL=http://localhost:4001
"""

import asyncio
import json
import logging
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator, Optional

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse

# --- Load .env from same directory as this script ---
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("llm-router")

# --- Config ---

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
ANTHROPIC_URL = "https://api.anthropic.com"
PORT = int(os.environ.get("PROXY_PORT", "4001"))

CLASSIFIER_MODEL = os.environ.get("CLASSIFIER_MODEL", "qwen2.5:7b")
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "qwen3-coder:30b")

METRICS_DB = os.environ.get("METRICS_DB", str(Path.home() / ".hermes" / "metrics.db"))

# Params stripped for ALL requests
STRIP_PARAMS = {
    "thinking",
    "interleaved_thinking",
    "output_config",
    "context_management",
}

# Beta header flags to strip for Ollama-bound requests
STRIP_BETA_FLAGS = {
    "interleaved-thinking-2025-05-14",
    "context-management-2025-06-27",
    "prompt-caching-2024-07-31",
    "extended-thinking-2025-02-19",
}

CLASSIFIER_PROMPT = """You are a task classifier for an LLM routing system.

Classify the following prompt as either "cloud" or "local".
Bias strongly toward "local". Only choose "cloud" when the prompt is PURE
strategy or design discussion with no concrete code task to carry out.

Route to "cloud" ONLY if the task is exclusively:
- Pure planning of a system, feature, or architecture (no code to write yet)
- High-level design decisions or evaluating tradeoffs in the abstract
- Open-ended reasoning or synthesis with no implementation step

Route to "local" for everything else, including:
- Writing, editing, or refactoring code
- Git commits or branch naming
- Writing tests or documentation
- Explaining code or debugging
- Simple questions or lookups
- File operations or shell commands

IMPORTANT: Executing, implementing, or building on an EXISTING plan is LOCAL
work — even when the message history contains earlier planning discussion.
A prior plan in the conversation does NOT make the current task cloud. If the
current ask is to actually do the work (write/change/fix code), it is local.
Only a request that is itself pure strategy/design, with no concrete code task,
is cloud.

Respond with ONLY the single word: cloud or local

Prompt to classify:
"""


# --- Metrics persistence (SQLite, stdlib only) ---


async def init_db() -> None:
    """Create the metrics table if it doesn't exist. Runs once at startup."""

    def _init() -> None:
        Path(METRICS_DB).parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(METRICS_DB)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS metrics (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts              TEXT    NOT NULL,
                    route           TEXT    NOT NULL,
                    model           TEXT    NOT NULL,
                    duration_ms     INTEGER NOT NULL,
                    tokens_in       INTEGER,
                    tokens_out      INTEGER,
                    tokens_per_sec  REAL,
                    streamed        INTEGER NOT NULL,
                    status_code     INTEGER NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    await asyncio.to_thread(_init)


async def record_metric(
    *,
    route: str,
    model: str,
    duration_ms: int,
    tokens_in: Optional[int] = None,
    tokens_out: Optional[int] = None,
    tokens_per_sec: Optional[float] = None,
    streamed: bool,
    status_code: int,
) -> None:
    """Insert a single metrics row. Never raises into the request path."""

    ts = datetime.now(timezone.utc).isoformat()

    def _insert() -> None:
        conn = sqlite3.connect(METRICS_DB)
        try:
            conn.execute(
                """
                INSERT INTO metrics
                    (ts, route, model, duration_ms, tokens_in, tokens_out,
                     tokens_per_sec, streamed, status_code)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts, route, model, duration_ms, tokens_in, tokens_out,
                    tokens_per_sec, 1 if streamed else 0, status_code,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    try:
        await asyncio.to_thread(_insert)
    except Exception as e:
        log.warning(f"Failed to record metric ({e})")


async def fetch_recent(limit: int = 50) -> list[dict]:
    """Return the most recent metrics rows, newest first."""

    def _fetch() -> list[dict]:
        conn = sqlite3.connect(METRICS_DB)
        try:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                "SELECT * FROM metrics ORDER BY id DESC LIMIT ?", (limit,)
            )
            return [dict(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    return await asyncio.to_thread(_fetch)


async def get_totals() -> dict:
    """Return aggregate counters across all recorded requests."""

    def _fetch() -> dict:
        conn = sqlite3.connect(METRICS_DB)
        try:
            conn.row_factory = sqlite3.Row
            cursor = conn.execute(
                """
                SELECT
                    COUNT(*)                                         AS total_requests,
                    SUM(CASE WHEN route = 'local' THEN 1 ELSE 0 END) AS local_requests,
                    SUM(CASE WHEN route = 'cloud' THEN 1 ELSE 0 END) AS cloud_requests,
                    COALESCE(SUM(tokens_in), 0)                      AS total_tokens_in,
                    COALESCE(SUM(tokens_out), 0)                     AS total_tokens_out
                FROM metrics
                """
            )
            return dict(cursor.fetchone())
        finally:
            conn.close()

    return await asyncio.to_thread(_fetch)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    log.info(f"Metrics DB ready: {METRICS_DB}")
    yield


app = FastAPI(lifespan=lifespan)


def clean_body(body: dict) -> dict:
    return {k: v for k, v in body.items() if k not in STRIP_PARAMS}


def clean_beta_header(value: str) -> str:
    flags = [f.strip() for f in value.split(",") if f.strip() not in STRIP_BETA_FLAGS]
    return ",".join(flags)


def passthrough_headers(original: dict) -> dict:
    headers = {}
    forward = {
        "content-type", "anthropic-version", "x-api-key",
        "authorization", "anthropic-beta"
    }
    for key, value in original.items():
        k = key.lower()
        if k in forward:
            if k == "anthropic-beta":
                cleaned = clean_beta_header(value)
                if cleaned:
                    headers[key] = cleaned
            else:
                headers[key] = value
    return headers


def extract_prompt(body: dict) -> str:
    """Extract the last user message text for classification."""
    messages = body.get("messages", [])
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content[:2000]  # cap at 2000 chars for classifier
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        return block.get("text", "")[:2000]
    return ""


# Extensions that, when seen attached to a filename, signal a concrete code task.
CODE_FILE_EXTENSIONS = (
    ".py", ".php", ".js", ".ts", ".go", ".rs", ".java",
    ".rb", ".sql", ".md", ".json", ".yaml", ".yml", ".sh",
)

# Verbs that, when they lead the prompt, mark it as implementation work.
IMPLEMENTATION_VERBS = (
    "implement", "write", "add", "fix", "refactor",
    "create", "update", "change", "edit",
)


def code_artifact_tiebreak(prompt: str) -> Optional[str]:
    """Detect concrete code artifacts that should force "local" routing.

    Runs before the LLM classifier. When a coding request carries planning
    chatter in its history, the classifier can misread it as a planning task;
    a hard code signal in the prompt overrides that. Returns a short reason
    string (for logging) when a signal is found, or None when nothing matches
    and the request should fall through to the LLM classifier.

    Pure function — no I/O, no global state.
    """

    # 1. Fenced code block — triple backticks anywhere mean code is present.
    if "```" in prompt:
        return "code_block"

    # 2. Diff content — either a git diff header, or two consecutive lines
    #    that start with + / - (a real hunk, not a stray bullet or sign).
    if "diff --git" in prompt:
        return "diff"
    lines = prompt.splitlines()
    for prev, curr in zip(lines, lines[1:]):
        prev_is_diff = prev[:1] in ("+", "-")
        curr_is_diff = curr[:1] in ("+", "-")
        if prev_is_diff and curr_is_diff:
            return "diff"

    # 3. File path — a token ending in a known code extension, or a
    #    word/word.ext shape (directory-ish path with an extension).
    for token in prompt.split():
        bare = token.strip("`'\"(),:;")  # drop surrounding punctuation
        lower = bare.lower()
        if lower.endswith(CODE_FILE_EXTENSIONS):
            return "file_path"
        # word/word.ext — a slash-separated path that ends in an extension.
        if "/" in bare and "." in bare.rsplit("/", 1)[-1]:
            return "file_path"

    # 4. Leading implementation verb — the very first word is an explicit
    #    instruction to build or modify something.
    first_word = prompt.lstrip().split(" ", 1)[0].strip(",:;").lower()
    if first_word in IMPLEMENTATION_VERBS:
        return "verb"

    # No hard code signal — let the LLM classifier decide.
    return None


async def classify(prompt: str) -> str:
    """Ask qwen2.5:7b whether this task should go cloud or local."""
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                f"{OLLAMA_URL}/api/generate",
                json={
                    "model": CLASSIFIER_MODEL,
                    "prompt": CLASSIFIER_PROMPT + prompt,
                    "stream": False,
                }
            )
            result = resp.json().get("response", "local").strip().lower()
            # ensure we only get cloud or local
            return "cloud" if "cloud" in result else "local"
    except Exception as e:
        log.warning(f"Classifier failed ({e}), defaulting to local")
        return "local"


def extract_tokens(data: dict) -> tuple[Optional[int], Optional[int]]:
    """Pull (tokens_in, tokens_out) from a response object.

    Handles both the Anthropic-compatible shape (usage.input_tokens /
    usage.output_tokens) and Ollama's native shape (prompt_eval_count /
    eval_count). Returns (None, None) when neither is present.
    """
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None

    usage = data.get("usage")
    if isinstance(usage, dict):
        tokens_in = usage.get("input_tokens")
        tokens_out = usage.get("output_tokens")

    if tokens_in is None:
        tokens_in = data.get("prompt_eval_count")
    if tokens_out is None:
        tokens_out = data.get("eval_count")

    return tokens_in, tokens_out


def tokens_per_sec(tokens_out: Optional[int], duration_ms: int) -> Optional[float]:
    """Output tokens per second, guarding against a zero duration."""
    if tokens_out and duration_ms > 0:
        return tokens_out / (duration_ms / 1000.0)
    return None


async def tap_and_stream(
    url: str,
    body: dict,
    headers: dict,
    *,
    route: str,
    model: str,
    capture_tokens: bool,
    start_time: float,
) -> AsyncIterator[bytes]:
    """Proxy a streaming response, yielding every chunk untouched.

    When capture_tokens is True, SSE lines are inspected as they pass through to
    pull token counts from the final usage event. A metrics row is written once
    the stream completes, so the client sees zero added latency.
    """
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None
    status_code = 200
    buffer = ""

    async with httpx.AsyncClient(timeout=300) as client:
        async with client.stream("POST", url, json=body, headers=headers) as resp:
            status_code = resp.status_code
            async for chunk in resp.aiter_bytes():
                yield chunk  # forward unmodified — client stream is byte-identical

                if not capture_tokens:
                    continue

                buffer += chunk.decode("utf-8", errors="ignore")
                lines = buffer.split("\n")
                buffer = lines.pop()  # keep trailing partial line for next chunk

                for line in lines:
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[len("data:"):].strip()
                    if not payload or payload == "[DONE]":
                        continue
                    try:
                        data = json.loads(payload)
                    except json.JSONDecodeError:
                        continue  # partial/non-JSON SSE line — normal mid-stream

                    # Anthropic SSE: message_start carries input_tokens,
                    # message_delta carries cumulative output_tokens.
                    message = data.get("message")
                    if isinstance(message, dict):
                        m_in, m_out = extract_tokens(message)
                        if m_in is not None:
                            tokens_in = m_in
                        if m_out is not None:
                            tokens_out = m_out
                    d_in, d_out = extract_tokens(data)
                    if d_in is not None:
                        tokens_in = d_in
                    if d_out is not None:
                        tokens_out = d_out

    duration_ms = int((time.time() - start_time) * 1000)
    await record_metric(
        route=route,
        model=model,
        duration_ms=duration_ms,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        tokens_per_sec=tokens_per_sec(tokens_out, duration_ms),
        streamed=True,
        status_code=status_code,
    )


@app.api_route("/v1/messages", methods=["POST"])
async def messages(request: Request):
    start_time = time.time()
    body = await request.json()
    is_streaming = body.get("stream", False)
    prompt = extract_prompt(body)
    payload = clean_body(body)

    # Code-artifact tie-breaker: a hard code signal forces local and skips
    # the LLM classifier entirely (avoids misreading planning history as cloud).
    tiebreak_reason = code_artifact_tiebreak(prompt)
    if tiebreak_reason is not None:
        decision = "local"
        log.info(f"TIEBREAK LOCAL | reason={tiebreak_reason} | {prompt[:80]}")
    else:
        decision = await classify(prompt)
    log.info(f"CLASSIFY: {decision.upper()} | stream={is_streaming} | prompt={prompt[:80]}...")

    if decision == "local":
        log.info(f"ROUTE LOCAL  | → ollama/{LOCAL_MODEL}")
        payload["model"] = LOCAL_MODEL
        target = f"{OLLAMA_URL}/v1/messages"
        headers = {"content-type": "application/json"}

        if is_streaming:
            return StreamingResponse(
                tap_and_stream(
                    target, payload, headers,
                    route="local", model=LOCAL_MODEL,
                    capture_tokens=True, start_time=start_time,
                ),
                media_type="text/event-stream",
            )
        async with httpx.AsyncClient(timeout=300) as client:
            resp = await client.post(target, json=payload, headers=headers)
        tokens_in, tokens_out = None, None
        try:
            tokens_in, tokens_out = extract_tokens(resp.json())
        except Exception:
            pass  # non-JSON or error body — record timing without tokens
        duration_ms = int((time.time() - start_time) * 1000)
        await record_metric(
            route="local", model=LOCAL_MODEL, duration_ms=duration_ms,
            tokens_in=tokens_in, tokens_out=tokens_out,
            tokens_per_sec=tokens_per_sec(tokens_out, duration_ms),
            streamed=False, status_code=resp.status_code,
        )
        return Response(content=resp.content, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "application/json"))
    else:
        log.info(f"ROUTE CLOUD  | → Anthropic")
        target = f"{ANTHROPIC_URL}/v1/messages"
        headers = passthrough_headers(dict(request.headers))

        if is_streaming:
            return StreamingResponse(
                tap_and_stream(
                    target, payload, headers,
                    route="cloud", model="anthropic",
                    capture_tokens=False, start_time=start_time,
                ),
                media_type="text/event-stream",
            )
        async with httpx.AsyncClient(timeout=300) as client:
            resp = await client.post(target, json=payload, headers=headers)
        duration_ms = int((time.time() - start_time) * 1000)
        await record_metric(
            route="cloud", model="anthropic", duration_ms=duration_ms,
            streamed=False, status_code=resp.status_code,
        )
        return Response(content=resp.content, status_code=resp.status_code,
                        media_type=resp.headers.get("content-type", "application/json"))


@app.api_route("/v1/messages/count_tokens", methods=["POST"])
async def count_tokens(request: Request):
    body = await request.json()
    log.info(f"COUNT TOKENS | {body.get('model', 'unknown')}")
    return Response(content=json.dumps({"input_tokens": 0}), media_type="application/json")


@app.get("/health")
async def health():
    return {"status": "ok", "ollama": OLLAMA_URL, "classifier": CLASSIFIER_MODEL, "local_model": LOCAL_MODEL}


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Hermes Dashboard</title>
<style>
  :root { color-scheme: dark; }
  body { font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 0;
         background: #0e1116; color: #e6edf3; }
  header { padding: 16px 24px; border-bottom: 1px solid #21262d; }
  header h1 { margin: 0; font-size: 18px; }
  header span { color: #7d8590; font-size: 13px; }
  main { padding: 24px; max-width: 1100px; margin: 0 auto; }
  h2 { font-size: 14px; text-transform: uppercase; letter-spacing: .05em;
       color: #7d8590; margin: 28px 0 12px; }
  .cards { display: flex; flex-wrap: wrap; gap: 12px; }
  .card { background: #161b22; border: 1px solid #21262d; border-radius: 8px;
          padding: 14px 18px; min-width: 120px; }
  .card .val { font-size: 24px; font-weight: 600; }
  .card .lbl { font-size: 12px; color: #7d8590; margin-top: 4px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid #21262d; }
  th { color: #7d8590; font-weight: 500; }
  td.num { text-align: right; font-variant-numeric: tabular-nums; }
  .pill { padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .pill.local { background: #1f6f3f33; color: #3fb950; }
  .pill.cloud { background: #1f6feb33; color: #58a6ff; }
  .empty { color: #7d8590; font-style: italic; padding: 12px 0; }
  .models li { list-style: none; padding: 8px 0; border-bottom: 1px solid #21262d; }
  .models ul { padding: 0; margin: 0; }
  .models .vram { color: #7d8590; font-size: 12px; margin-left: 8px; }
</style>
</head>
<body>
<header>
  <h1>Hermes <span>· live routing dashboard</span></h1>
</header>
<main>
  <h2>Loaded Models</h2>
  <div id="models" class="models"><div class="empty">Loading…</div></div>

  <h2>Totals</h2>
  <div id="totals" class="cards"></div>

  <h2>Recent Requests</h2>
  <table>
    <thead><tr>
      <th>Time</th><th>Route</th><th>Model</th><th class="num">ms</th>
      <th class="num">In</th><th class="num">Out</th><th class="num">tok/s</th><th class="num">Status</th>
    </tr></thead>
    <tbody id="rows"><tr><td colspan="8" class="empty">Loading…</td></tr></tbody>
  </table>
</main>
<script>
const fmtBytes = b => b ? (b / 1e9).toFixed(1) + ' GB' : '—';
const fmtTime = ts => { try { return new Date(ts).toLocaleTimeString(); } catch { return ts; } };
const num = v => (v === null || v === undefined) ? '—' : v;

function renderModels(data) {
  const el = document.getElementById('models');
  const models = (data && data.models) || [];
  if (!models.length) { el.innerHTML = '<div class="empty">No models loaded / Ollama unreachable</div>'; return; }
  el.innerHTML = '<ul>' + models.map(m =>
    `<li><strong>${m.name || m.model || '?'}</strong>` +
    `<span class="vram">${fmtBytes(m.size_vram)} VRAM`+
    (m.size && m.size !== m.size_vram ? ` · ${fmtBytes(m.size)} total` : '') + `</span></li>`
  ).join('') + '</ul>';
}

function renderTotals(t) {
  t = t || {};
  const cards = [
    ['Requests', num(t.total_requests)],
    ['Local', num(t.local_requests)],
    ['Cloud', num(t.cloud_requests)],
    ['Tokens In', num(t.total_tokens_in)],
    ['Tokens Out', num(t.total_tokens_out)],
  ];
  document.getElementById('totals').innerHTML = cards.map(([lbl, val]) =>
    `<div class="card"><div class="val">${val}</div><div class="lbl">${lbl}</div></div>`
  ).join('');
}

function renderRows(rows) {
  const tb = document.getElementById('rows');
  if (!rows || !rows.length) { tb.innerHTML = '<tr><td colspan="8" class="empty">No requests yet</td></tr>'; return; }
  tb.innerHTML = rows.map(r => {
    const tps = r.tokens_per_sec != null ? r.tokens_per_sec.toFixed(1) : '—';
    return `<tr>
      <td>${fmtTime(r.ts)}</td>
      <td><span class="pill ${r.route}">${r.route}</span></td>
      <td>${r.model}</td>
      <td class="num">${num(r.duration_ms)}</td>
      <td class="num">${num(r.tokens_in)}</td>
      <td class="num">${num(r.tokens_out)}</td>
      <td class="num">${tps}</td>
      <td class="num">${num(r.status_code)}</td>
    </tr>`;
  }).join('');
}

async function load() {
  try {
    const [ps, metrics] = await Promise.all([
      fetch('/api/ps').then(r => r.json()).catch(() => ({ models: [] })),
      fetch('/api/metrics').then(r => r.json()).catch(() => ({ metrics: [], totals: {} })),
    ]);
    renderModels(ps);
    renderTotals(metrics.totals);
    renderRows(metrics.metrics);
  } catch (e) { console.error(e); }
}

load();
setInterval(load, 2000);
</script>
</body>
</html>"""


@app.get("/api/metrics")
async def api_metrics():
    """Recent request history plus aggregate totals, for the dashboard."""
    try:
        return {"metrics": await fetch_recent(), "totals": await get_totals()}
    except Exception as e:
        log.warning(f"Failed to read metrics ({e})")
        return {"metrics": [], "totals": {}}


@app.get("/api/ps")
async def api_ps():
    """Proxy Ollama's /api/ps for the live models panel. Best-effort."""
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{OLLAMA_URL}/api/ps")
            if resp.status_code == 200:
                return resp.json()
            log.warning(f"Ollama /api/ps returned {resp.status_code}")
    except Exception as e:
        log.warning(f"Ollama /api/ps unreachable ({e})")
    return {"models": []}


@app.get("/dashboard")
async def dashboard():
    return Response(content=DASHBOARD_HTML, media_type="text/html")


if __name__ == "__main__":
    import uvicorn
    log.info(f"Starting LLM router on port {PORT}")
    log.info(f"Ollama: {OLLAMA_URL}")
    log.info(f"Classifier: {CLASSIFIER_MODEL}")
    log.info(f"Local model: {LOCAL_MODEL}")
    log.info(f"Metrics DB: {METRICS_DB}")
    log.info(f"Dashboard: http://localhost:{PORT}/dashboard")
    uvicorn.run(app, host="0.0.0.0", port=PORT)
