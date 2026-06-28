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

import json
import logging
import os
from pathlib import Path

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

app = FastAPI()

# --- Config ---

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
ANTHROPIC_URL = "https://api.anthropic.com"
PORT = int(os.environ.get("PROXY_PORT", "4001"))

CLASSIFIER_MODEL = os.environ.get("CLASSIFIER_MODEL", "qwen2.5:7b")
LOCAL_MODEL = os.environ.get("LOCAL_MODEL", "qwen3-coder:30b")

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

Route to "cloud" if the task involves:
- Planning a system, feature, or architecture
- High-level design decisions
- Complex multi-step reasoning or analysis
- Evaluating tradeoffs or strategies
- Anything requiring deep judgment or synthesis

Route to "local" for everything else, including:
- Writing, editing, or refactoring code
- Git commits or branch naming
- Writing tests or documentation
- Explaining code or debugging
- Simple questions or lookups
- File operations or shell commands

Respond with ONLY the single word: cloud or local

Prompt to classify:
"""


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


async def stream_response(url: str, body: dict, headers: dict):
    async with httpx.AsyncClient(timeout=300) as client:
        async with client.stream("POST", url, json=body, headers=headers) as resp:
            async for chunk in resp.aiter_bytes():
                yield chunk


@app.api_route("/v1/messages", methods=["POST"])
async def messages(request: Request):
    body = await request.json()
    is_streaming = body.get("stream", False)
    prompt = extract_prompt(body)
    payload = clean_body(body)

    decision = await classify(prompt)
    log.info(f"CLASSIFY: {decision.upper()} | stream={is_streaming} | prompt={prompt[:80]}...")

    if decision == "local":
        log.info(f"ROUTE LOCAL  | → ollama/{LOCAL_MODEL}")
        payload["model"] = LOCAL_MODEL
        target = f"{OLLAMA_URL}/v1/messages"
        headers = {"content-type": "application/json"}

        if is_streaming:
            return StreamingResponse(
                stream_response(target, payload, headers),
                media_type="text/event-stream",
            )
        async with httpx.AsyncClient(timeout=300) as client:
            resp = await client.post(target, json=payload, headers=headers)
            return Response(content=resp.content, status_code=resp.status_code,
                            media_type=resp.headers.get("content-type", "application/json"))
    else:
        log.info(f"ROUTE CLOUD  | → Anthropic")
        target = f"{ANTHROPIC_URL}/v1/messages"
        headers = passthrough_headers(dict(request.headers))

        if is_streaming:
            return StreamingResponse(
                stream_response(target, payload, headers),
                media_type="text/event-stream",
            )
        async with httpx.AsyncClient(timeout=300) as client:
            resp = await client.post(target, json=payload, headers=headers)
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


if __name__ == "__main__":
    import uvicorn
    log.info(f"Starting LLM router on port {PORT}")
    log.info(f"Ollama: {OLLAMA_URL}")
    log.info(f"Classifier: {CLASSIFIER_MODEL}")
    log.info(f"Local model: {LOCAL_MODEL}")
    uvicorn.run(app, host="0.0.0.0", port=PORT)
