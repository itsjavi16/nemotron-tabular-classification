"""Live predictions for the Streamlit app: XGBoost (always) and Nemotron via a local Ollama server (optional)."""
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.parse_response import parse_response  # noqa: E402
from src.prompts import (  # noqa: E402
    build_few_shot_prompt,
    build_zero_shot_prompt,
    build_zero_shot_prompt_no_reasoning,
)
from src.serialize import serialize_row  # noqa: E402

ASSETS = Path(__file__).resolve().parent / "assets"
OLLAMA_HOST = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")

# The five fixed few-shot examples used in notebooks 03 and 04 (sampled from the training split, seed 1)
FEW_SHOT_EXAMPLES = [
    {"age": 22, "sex": "Female", "marital_status": "never_married",
     "occupation": "property_real_estate_or_community_association_manager", "state": "MI", "label_name": "college"},
    {"age": 62, "sex": "Female", "marital_status": "divorced",
     "occupation": "retail_salesperson", "state": "FL", "label_name": "college"},
    {"age": 57, "sex": "Female", "marital_status": "married_present",
     "occupation": "registered_nurse", "state": "GA", "label_name": "not_college"},
    {"age": 28, "sex": "Male", "marital_status": "married_present",
     "occupation": "postsecondary_teacher", "state": "NE", "label_name": "college"},
    {"age": 30, "sex": "Female", "marital_status": "married_present",
     "occupation": "nursing_assistant", "state": "TX", "label_name": "not_college"},
]

# Live configurations: the setups from the experiments, with their measured test accuracy
LIVE_CONFIGS = {
    "Nano 4B few-shot": {"model": "nemotron-3-nano:4b", "prompt": "few_shot", "think": True,
                         "max_tokens": 1024, "num_ctx": 4096, "timeout": 120},
    "Nano 4B zero-shot": {"model": "nemotron-3-nano:4b", "prompt": "zero_shot", "think": True,
                          "max_tokens": 1024, "num_ctx": 4096, "timeout": 120},
    "Nano 30B zero-shot (reasoning off)": {"model": "nemotron-3-nano:30b-a3b-q4_K_M", "prompt": "no_reasoning",
                                           "think": False, "max_tokens": 2048, "num_ctx": 8192, "timeout": 300},
    "Nano 30B zero-shot (reasoning on)": {"model": "nemotron-3-nano:30b-a3b-q4_K_M", "prompt": "zero_shot",
                                          "think": True, "max_tokens": 2048, "num_ctx": 8192, "timeout": 300},
}


# ---------- XGBoost ----------

def load_xgb():
    model = xgb.XGBClassifier()
    model.load_model(ASSETS / "xgb_model.json")
    encoders = json.loads((ASSETS / "encoders.json").read_text())
    return model, encoders


def xgb_predict(model, encoders: dict, person: dict) -> float:
    """Probability that ``person`` is college-educated."""
    row = {}
    for col in encoders["_features"]:
        if col in encoders and not col.startswith("_"):
            classes = encoders[col]
            value = str(person[col])
            row[col] = classes.index(value) if value in classes else -1
        else:
            row[col] = person[col]
    X = pd.DataFrame([row], columns=encoders["_features"])
    return float(model.predict_proba(X)[0, 1])


# ---------- Nemotron via Ollama ----------

def ollama_status(host: str = OLLAMA_HOST) -> dict:
    """Which Nemotron models are available locally. {'running': bool, 'models': set[str]}"""
    try:
        tags = requests.get(f"{host}/api/tags", timeout=2).json()
        return {"running": True, "models": {m["name"] for m in tags.get("models", [])}}
    except (requests.RequestException, ValueError):
        return {"running": False, "models": set()}


def build_messages(person: dict, prompt: str) -> list:
    if prompt == "few_shot":
        return build_few_shot_prompt(person, FEW_SHOT_EXAMPLES)
    if prompt == "no_reasoning":
        return build_zero_shot_prompt_no_reasoning(person)
    return build_zero_shot_prompt(person)


def ask_nemotron(person: dict, config: dict, host: str = OLLAMA_HOST) -> dict:
    """Classify one person with Nemotron. Returns label, reasoning, answer text, seconds, tokens or an error."""
    payload = {
        "model": config["model"],
        "messages": build_messages(person, config["prompt"]),
        "stream": False,
        "think": config["think"],
        "options": {"temperature": 0.1, "num_predict": config["max_tokens"], "num_ctx": config["num_ctx"]},
    }
    start = time.time()
    try:
        r = requests.post(f"{host}/api/chat", json=payload, timeout=config["timeout"])
        if r.status_code == 400 and "think" in r.text.lower():
            # This Ollama build / model doesn't accept the think flag: fall back to the model default
            payload.pop("think")
            r = requests.post(f"{host}/api/chat", json=payload, timeout=config["timeout"])
        r.raise_for_status()
        data = r.json()
    except requests.RequestException as e:
        return {"error": str(e), "seconds": time.time() - start}
    message = data.get("message", {})
    content = message.get("content", "") or ""
    label, inline_trace = parse_response(content)
    return {
        "label": label,
        "reasoning": (message.get("thinking") or inline_trace or "").strip(),
        "answer": content.strip(),
        "seconds": time.time() - start,
        "tokens": data.get("eval_count"),
    }


def describe(person: dict) -> str:
    return serialize_row(person)
