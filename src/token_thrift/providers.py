"""Send one request to one model. Only a rate limit is waited out here; the route decides everything else."""

from __future__ import annotations

import contextlib
import os
import time
from typing import Any

import httpx

from token_thrift.config import Model, Usage


class ProviderError(RuntimeError):
    """The model gave no answer. `charged` is False when the provider surely did not run the request."""

    def __init__(self, message: str, charged: bool = False) -> None:
        super().__init__(message)
        self.charged = charged


def answer_text(message: dict[str, Any]) -> str:
    """The text to check: the content, or the arguments of the first tool call."""
    if message.get("content"):
        return str(message["content"])
    for call in message.get("tool_calls") or []:
        return str(call.get("function", {}).get("arguments") or "")
    return ""


MAX_WAITS = 5


def _wait_time(r: httpx.Response) -> float:
    try:
        return float(r.headers.get("retry-after", "")) + 1
    except ValueError:
        return 20.0


def _post(
    client: httpx.Client, model: Model, path: str, body: dict, headers: dict[str, str]
) -> dict[str, Any]:
    url = model.base_url.rstrip("/") + path
    try:
        r = client.post(url, json=body, headers=headers, timeout=model.timeout)
        for _ in range(MAX_WAITS):
            if r.status_code != 429 or _wait_time(r) > model.max_wait:
                break
            time.sleep(_wait_time(r))
            r = client.post(url, json=body, headers=headers, timeout=model.timeout)
    except httpx.ConnectError:
        raise ProviderError(f"{model.name}: cannot connect to {model.base_url}") from None
    except httpx.HTTPError as e:
        raise ProviderError(f"{model.name}: no reply ({type(e).__name__})", charged=True) from None
    if r.is_error:
        raise ProviderError(f"{model.name}: HTTP {r.status_code}: {r.text[:200]}")
    try:
        data = r.json()
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise ProviderError(f"{model.name}: the reply is not JSON", charged=True)
    return data


def _openai(
    client: httpx.Client, model: Model, messages: list[dict], params: dict
) -> tuple[dict, Usage, str]:
    headers = {}
    if model.key_env:
        key = os.environ.get(model.key_env)
        if not key:
            raise ProviderError(f"{model.name}: {model.key_env} is not set")
        headers["Authorization"] = f"Bearer {key}"
    body = {**params, "model": model.model, "messages": messages}
    data = _post(client, model, "/chat/completions", body, headers)
    try:
        choice = data["choices"][0]
        message = choice["message"]
        u = data["usage"]
        details = u.get("prompt_tokens_details") or {}
        usage = Usage(
            input=u["prompt_tokens"],
            output=u["completion_tokens"],
            cached=details.get("cached_tokens") or 0,
            cache_write=details.get("cache_write_tokens") or 0,
        )
    except (KeyError, IndexError, TypeError):
        raise ProviderError(f"{model.name}: the reply has an unknown shape", charged=True) from None
    return message, usage, choice.get("finish_reason") or "stop"


def _ollama(
    client: httpx.Client, model: Model, messages: list[dict], params: dict
) -> tuple[dict, Usage, str]:
    """Ollama's own API, because its OpenAI-style one cannot set the context length."""
    if params.get("tools"):
        raise ProviderError(f"{model.name}: tools are not sent to local models")
    options = dict(params.get("options") or {})
    if "temperature" in params:
        options.setdefault("temperature", params["temperature"])
    options.setdefault("num_predict", params["max_completion_tokens"])
    body = {
        "model": model.model,
        "messages": messages,
        "stream": False,
        "think": bool(params.get("think", False)),
        "options": options,
    }
    data = _post(client, model, "/api/chat", body, {})
    try:
        message = {"role": "assistant", "content": data["message"]["content"]}
    except (KeyError, TypeError):
        raise ProviderError(f"{model.name}: the reply has no message") from None
    usage = Usage(input=data.get("prompt_eval_count") or 0, output=data.get("eval_count") or 0)
    return message, usage, data.get("done_reason") or "stop"


def unload(client: httpx.Client, model: Model) -> None:
    """Ollama keeps old prompts in RAM, which can fill a small computer. Unloading the model clears them."""
    with contextlib.suppress(ProviderError):  # the next request shows the problem, if there is one
        _post(client, model, "/api/generate", {"model": model.model, "keep_alive": 0}, {})


_SEND = {"openai": _openai, "ollama": _ollama}


def prepare(model: Model, params: dict[str, Any]) -> dict[str, Any]:
    """The caller's parameters, without those the model does not accept, plus the model's own settings."""
    p = {k: v for k, v in params.items() if k not in model.drop}
    if "max_tokens" in p:
        p.setdefault("max_completion_tokens", p["max_tokens"])
        del p["max_tokens"]
    p.setdefault("max_completion_tokens", model.max_output)
    return {**p, **model.params, **(model.tool_params if p.get("tools") else {})}


def send(client: httpx.Client, model: Model, messages: list[dict], params: dict) -> tuple[dict, Usage, str]:
    """(message, usage, finish reason) from one model. `params` come from `prepare`."""
    return _SEND[model.provider](client, model, messages, params)
