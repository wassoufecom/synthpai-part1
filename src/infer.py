"""Minimal OpenAI-compatible inference client (works with OpenAI or local Ollama)."""
import os, json, time
from openai import OpenAI

def get_client():
    # For Ollama: base_url=http://localhost:11434/v1 and api_key="ollama"
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")
    api_key = os.getenv("OPENAI_API_KEY", "ollama")
    # Convenience: if using local Ollama key but no base URL, default to local Ollama endpoint.
    if not base_url and api_key == "ollama":
        base_url = "http://localhost:11434/v1"
    if base_url:
        return OpenAI(base_url=base_url, api_key=api_key)
    return OpenAI(api_key=api_key)

def call_model(client, model, system_prompt, user_prompt, temperature=0.1, max_tokens=1200):
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    dt = time.time() - t0
    text = resp.choices[0].message.content
    usage = getattr(resp, "usage", None)
    meta = {
        "model": model,
        "latency_s": round(dt, 3),
        "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
        "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
        "total_tokens": getattr(usage, "total_tokens", None) if usage else None,
    }
    return text, meta
