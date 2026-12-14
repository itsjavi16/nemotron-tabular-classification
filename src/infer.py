"""Run a Nemotron Nano model through a local Ollama server.

Replaces the old (empty) infer_local.py / infer_fds.py: the only difference
between the laptop and the FDS workstation runs was the model name and the
token/context limits, so both are parameters here.

    from src.infer import classify_row, check_ollama, MODELS
    check_ollama(MODELS["30b"])
    result = classify_row(messages, model=MODELS["30b"], **SETTINGS["30b"])
"""
import time

import requests

from src.parse_response import parse_response

OLLAMA_URL = "http://localhost:11434/v1/chat/completions"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"

MODELS = {
    "4b": "nemotron-3-nano:4b",                 # laptop, RTX 4060 8 GB
    "30b": "nemotron-3-nano:30b-a3b-q4_K_M",    # FDS workstation, RTX 5000 Ada 32 GB
}

# Settings used in the reported runs.
SETTINGS = {
    "4b": {"max_tokens": 1024, "num_ctx": 4096, "timeout": 120},
    "30b": {"max_tokens": 2048, "num_ctx": 8192, "timeout": 180},
}


def check_ollama(model: str) -> bool:
    """Return True if Ollama is reachable and ``model`` has been pulled."""
    try:
        tags = requests.get(OLLAMA_TAGS_URL, timeout=5).json()
    except requests.RequestException as e:
        print(f"Ollama not reachable ({e}). Start it with: ollama serve")
        return False
    names = [m["name"] for m in tags.get("models", [])]
    if model not in names:
        print(f"Model not found: {model}. Run: ollama pull {model}")
        return False
    return True


def classify_row(messages: list, model: str, max_tokens: int = 1024,
                 num_ctx: int = 4096, temperature: float = 0.1,
                 timeout: int = 120, url: str = OLLAMA_URL) -> dict:
    """Send one chat request and return label, reasoning trace, raw text, latency and tokens.

    Network or server errors return label ``"ERROR"`` instead of raising, so a
    long batch run is not lost to one bad request.
    """
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "options": {"num_ctx": num_ctx},
    }
    start = time.time()
    try:
        response = requests.post(url, json=payload, timeout=timeout).json()
        content = response["choices"][0]["message"]["content"]
        tokens = response.get("usage", {}).get("completion_tokens", 0)
        label, trace = parse_response(content)
    except Exception as e:  # noqa: BLE001 - keep batch runs alive
        label, trace, tokens, content = "ERROR", str(e), 0, str(e)
    return {
        "label": label,
        "trace": trace,
        "raw": content,
        "time_ms": round((time.time() - start) * 1000),
        "tokens": tokens,
    }
