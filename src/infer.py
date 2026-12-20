"""Model client for local Ollama and hosted OpenAI-compatible APIs.

Stage 3 goals:
- preserve existing local/Ollama behavior
- support stronger hosted models via OpenAI-compatible providers (e.g. OpenRouter)
- configurable timeout/retries/backoff
- no secrets logged; no paid calls made by this module alone
"""
from __future__ import annotations

import os
import time
from typing import Any

from openai import OpenAI

# Approximate pricing table (USD per 1M tokens). Verify before paid runs.
# Sources should be checked at run time by operator; values may change.
MODEL_PRICING_USD_PER_M = {
    "openai/gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "openai/gpt-4o": {"input": 2.50, "output": 10.00},
    "google/gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "google/gemini-2.5-pro-preview": {"input": 1.25, "output": 10.00},
    "deepseek/deepseek-chat": {"input": 0.32, "output": 0.89},
    "deepseek/deepseek-chat-v3-0324": {"input": 0.25, "output": 1.00},
    "qwen/qwen-2.5-72b-instruct": {"input": 0.36, "output": 0.40},
    "meta-llama/llama-3.3-70b-instruct": {"input": 0.59, "output": 0.79},
    "mistralai/mistral-large-2512": {"input": 0.50, "output": 1.50},
}

PROVIDER_DEFAULTS = {
    "ollama": {"base_url": "http://localhost:11434/v1", "api_key_env": "OPENAI_API_KEY", "default_key": "ollama"},
    "openai": {"base_url": None, "api_key_env": "OPENAI_API_KEY", "default_key": None},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY", "default_key": None},
    "deepseek": {"base_url": "https://api.deepseek.com", "api_key_env": "DEEPSEEK_API_KEY", "default_key": None},
    "together": {"base_url": "https://api.together.xyz/v1", "api_key_env": "TOGETHER_API_KEY", "default_key": None},
}


def _resolve_provider_config(provider: str | None = None, base_url: str | None = None, api_key: str | None = None) -> dict[str, Any]:
    provider = (provider or os.getenv("MODEL_PROVIDER") or "").strip().lower()
    base_url = base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")
    api_key = api_key or os.getenv("OPENAI_API_KEY")

    # Backward-compatible auto-detection
    if not provider:
        if base_url and "openrouter.ai" in base_url:
            provider = "openrouter"
        elif base_url and "api.deepseek.com" in base_url:
            provider = "deepseek"
        elif (api_key == "ollama") or (base_url and "11434" in base_url):
            provider = "ollama"
        elif os.getenv("OPENROUTER_API_KEY") and not api_key:
            provider = "openrouter"
            api_key = os.getenv("OPENROUTER_API_KEY")
        else:
            provider = "openai" if api_key else "ollama"

    defaults = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["openai"])
    if not base_url:
        base_url = defaults["base_url"]
    if not api_key:
        api_key = os.getenv(defaults["api_key_env"]) or defaults["default_key"]

    # Convenience: local Ollama
    if provider == "ollama" and not base_url:
        base_url = "http://localhost:11434/v1"
    if provider == "ollama" and not api_key:
        api_key = "ollama"

    return {"provider": provider, "base_url": base_url, "api_key": api_key}


def get_client(provider: str | None = None, base_url: str | None = None, api_key: str | None = None, timeout_s: float = 120.0):
    cfg = _resolve_provider_config(provider=provider, base_url=base_url, api_key=api_key)
    kwargs: dict[str, Any] = {"timeout": timeout_s}
    if cfg["api_key"]:
        kwargs["api_key"] = cfg["api_key"]
    if cfg["base_url"]:
        kwargs["base_url"] = cfg["base_url"]
    client = OpenAI(**kwargs)
    # attach resolved config for logging (never includes secret value)
    client._synthpai_provider = cfg["provider"]  # type: ignore[attr-defined]
    client._synthpai_base_url = cfg["base_url"]  # type: ignore[attr-defined]
    return client


def estimate_cost_usd(model: str, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
    pricing = MODEL_PRICING_USD_PER_M.get(model)
    if not pricing or prompt_tokens is None or completion_tokens is None:
        return None
    return round((prompt_tokens / 1_000_000) * pricing["input"] + (completion_tokens / 1_000_000) * pricing["output"], 8)


def call_model(client, model, system_prompt, user_prompt, temperature=0.1, max_tokens=1200, max_retries=2, retry_backoff_s=2.0):
    last_err = None
    for attempt in range(max_retries + 1):
        t0 = time.time()
        try:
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
            if text is None:
                # Some providers/models may return null content; keep pipeline alive.
                text = ""
            usage = getattr(resp, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
            completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
            total_tokens = getattr(usage, "total_tokens", None) if usage else None
            meta = {
                "model": model,
                "provider": getattr(client, "_synthpai_provider", None),
                "base_url": getattr(client, "_synthpai_base_url", None),
                "latency_s": round(dt, 3),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "estimated_cost_usd": estimate_cost_usd(model, prompt_tokens, completion_tokens),
                "attempt": attempt + 1,
                "empty_content": text == "",
            }
            return text, meta
        except Exception as e:
            last_err = e
            if attempt >= max_retries:
                break
            time.sleep(retry_backoff_s * (2 ** attempt))
    raise RuntimeError(f"Model call failed after {max_retries + 1} attempts: {type(last_err).__name__}: {last_err}") from last_err

