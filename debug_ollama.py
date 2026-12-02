"""Run this when you see HTTP 400 from Ollama. It prints the real error message.

    python debug_ollama.py
Needs LLM_MODEL (and optionally LLM_BASE_URL) in the environment.
"""
import os
import sys

import requests

base = os.environ.get("LLM_BASE_URL", "http://localhost:11434").rstrip("/")
model = os.environ.get("LLM_MODEL", "")
print("Base URL:", base, "| Model:", repr(model))

try:
    tags = requests.get(f"{base}/api/tags", timeout=10).json()
    names = [m["name"] for m in tags.get("models", [])]
    print("Models installed:", names)
    if model not in names and f"{model}:latest" not in names:
        print(">>> LLM_MODEL does not match an installed model. Use one of the names above exactly.")
except Exception as exc:
    sys.exit(f">>> Cannot reach Ollama at {base}: {exc}")

for label, body in {
    "tiny request": {"model": model, "messages": [{"role": "user", "content": "Say hi"}], "stream": False},
    "json format + num_ctx": {
        "model": model, "stream": False, "format": "json",
        "messages": [{"role": "user", "content": 'Reply as JSON {"answer": "hi"}'}],
        "options": {"temperature": 0, "num_ctx": 8192},
    },
}.items():
    r = requests.post(f"{base}/api/chat", json=body, timeout=300)
    print(f"[{label}] HTTP {r.status_code}: {r.text[:300]}")
