"""Answer a task with the first model on its route whose answer passes the checks."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from token_thrift.checks import run_checks
from token_thrift.config import Config, Model, Route, Usage
from token_thrift.ledger import BudgetExceeded, Ledger
from token_thrift.providers import ProviderError, answer_text, prepare, send, unload
from token_thrift.trim import size, trim


class NoAnswer(RuntimeError):
    """No model on the route gave an answer. The message lists the reason for each."""


@dataclass
class Result:
    message: dict[str, Any]
    model: str
    source: str  # "model" or "cache"
    ok: bool  # did the answer pass every check?
    cost: float
    baseline: float  # estimated price of the same answer from the baseline model
    tries: int
    usage: Usage
    finish: str = "stop"
    problems: list[str] = field(
        default_factory=list
    )  # why earlier answers, or this one, were not good enough

    @property
    def text(self) -> str:
        return answer_text(self.message)


def _last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m["role"] == "user":
            c = m.get("content")
            return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
    return ""


def _most_tokens(messages: list[dict], params: dict) -> int:
    """More input tokens than the request will have in practice; English is near 4.5 characters per token."""
    extra = {k: params[k] for k in ("tools", "response_format") if k in params}
    return (size(messages) + len(json.dumps(extra))) // 2 + 100


class Thrift:
    """Use one object for the whole program. It is safe to call from several threads."""

    def __init__(self, config: Config, client: httpx.Client | None = None) -> None:
        self.config = config
        self.ledger = Ledger(config)
        self._client = client or httpx.Client()
        self._answers: Counter[str] = Counter()
        self._lock = threading.Lock()

    def close(self) -> None:
        self.ledger.close()
        self._client.close()

    def ask(self, task: str, messages: list[dict[str, Any]], **params: Any) -> Result:
        """Answer `messages` by the route named `task`.

        The last answer is returned with `ok=False` when no answer passed the checks. Raises `NoAnswer`
        when there is none, and `BudgetExceeded` when that is because of the budget.
        """
        route = self.config.routes[task]
        short = trim(messages, route.trim, route.keep_turns)
        full_size, short_size = size(messages), size(short)

        key = self._key(route, short, params) if route.cache else ""
        if key and (hit := self.ledger.saved_answer(key, route.cache_days)):
            return self._finish(
                route,
                hit["message"],
                hit["model"],
                "cache",
                True,
                0.0,
                0,
                Usage(**hit["usage"]),
                hit["finish"],
                [],
                full_size,
                short_size,
            )

        problems: list[str] = []
        cost, tries, over_budget = 0.0, 0, False
        last: tuple[dict, str, Usage, str] | None = None
        for name in route.steps:
            model = self.config.models[name]
            ready = prepare(model, params)
            worst = model.worst_cost(_most_tokens(short, ready), ready["max_completion_tokens"])
            try:
                call = self.ledger.hold(task, name, worst)
            except BudgetExceeded as e:
                problems.append(f"budget: {e}")
                over_budget = True
                continue
            tries += 1
            start = time.monotonic()
            try:
                message, usage, finish = send(self._client, model, short, ready)
            except ProviderError as e:
                seconds = time.monotonic() - start
                if e.charged and worst:
                    self.ledger.unclear(call, seconds)
                    cost += worst
                else:
                    self.ledger.settle(call, "error", 0.0, Usage(), seconds, [str(e)])
                problems.append(str(e))
                continue
            self._free_memory(model)
            price = model.cost(usage)
            cost += price
            found = ["cut off"] if finish == "length" else []
            found += run_checks(route.checks, answer_text(message), _last_user_text(short))
            self.ledger.settle(
                call, "rejected" if found else "ok", price, usage, time.monotonic() - start, found
            )
            last = (message, name, usage, finish)
            if not found:
                if key:
                    value = {"message": message, "model": name, "usage": asdict(usage), "finish": finish}
                    self.ledger.save_answer(key, value)
                return self._finish(
                    route,
                    message,
                    name,
                    "model",
                    True,
                    cost,
                    tries,
                    usage,
                    finish,
                    problems,
                    full_size,
                    short_size,
                )
            problems.append(f"{name}: {', '.join(found)}")

        if last is None:
            kind = BudgetExceeded if over_budget else NoAnswer
            raise kind(f"no answer for '{task}': " + "; ".join(problems))
        message, name, usage, finish = last
        return self._finish(
            route, message, name, "model", False, cost, tries, usage, finish, problems, full_size, short_size
        )

    def _free_memory(self, model: Model) -> None:
        if model.provider != "ollama" or not model.unload_every:
            return
        with self._lock:
            self._answers[model.name] += 1
            due = self._answers[model.name] % model.unload_every == 0
        if due:
            unload(self._client, model)

    def _key(self, route: Route, messages: list[dict], params: dict) -> str:
        """Changes with the prompt, the parameters, the route and the settings of its models."""
        models = [asdict(self.config.models[s]) for s in route.steps]
        blob = json.dumps([asdict(route), models, messages, params], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _finish(
        self,
        route: Route,
        message: dict,
        name: str,
        source: str,
        ok: bool,
        cost: float,
        tries: int,
        usage: Usage,
        finish: str,
        problems: list[str],
        full_size: int,
        short_size: int,
    ) -> Result:
        # The baseline would have read the prompt as it was before trimming.
        full_input = round(usage.input * full_size / max(short_size, 1))
        base: Model = self.config.models[self.config.baseline]
        baseline = base.cost(Usage(input=full_input, output=usage.output))
        self.ledger.request(route.name, name, source, ok, tries, cost, baseline, full_input - usage.input)
        return Result(message, name, source, ok, cost, baseline, tries, usage, finish, problems)
