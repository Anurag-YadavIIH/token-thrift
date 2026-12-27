"""Read thrift.toml: the models with their prices, and one route per kind of task."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from token_thrift.checks import CHECKS
from token_thrift.trim import TRIMMERS

PROVIDERS = ("openai", "ollama")


class ConfigError(ValueError):
    """The configuration cannot be used. The message says which entry is wrong."""


@dataclass(frozen=True)
class Usage:
    """Tokens of one answer as the provider reported them. `input` includes cached and written tokens."""

    input: int = 0
    output: int = 0
    cached: int = 0
    cache_write: int = 0


@dataclass(frozen=True)
class Model:
    """One model at one provider. Prices are US dollars per million tokens."""

    name: str
    provider: str
    model: str
    base_url: str
    input: float
    output: float
    cached: float | None = None
    cache_write: float | None = None
    key_env: str = ""
    max_output: int = 4096
    timeout: float = 120.0
    max_wait: float = 0.0  # wait up to this many seconds when the provider says that a rate limit was reached
    unload_every: int = 0  # Ollama only: free the memory after this many answers; 0 is never
    params: dict[str, Any] = field(default_factory=dict)
    tool_params: dict[str, Any] = field(default_factory=dict)  # added when the request has tools
    drop: tuple[str, ...] = ()

    def cost(self, u: Usage) -> float:
        cached = self.input if self.cached is None else self.cached
        write = self.input if self.cache_write is None else self.cache_write
        plain = max(u.input - u.cached - u.cache_write, 0)
        total = plain * self.input + u.cached * cached + u.cache_write * write + u.output * self.output
        return total / 1_000_000

    def worst_cost(self, input_tokens: int, output_tokens: int) -> float:
        rate = max(self.input, self.cache_write or 0)
        return (input_tokens * rate + output_tokens * self.output) / 1_000_000


@dataclass(frozen=True)
class Route:
    """How one kind of task is answered: models to try in order, and the checks an answer must pass."""

    name: str
    steps: tuple[str, ...]
    checks: tuple[dict[str, Any], ...] = ()
    trim: tuple[str, ...] = ()
    keep_turns: int | None = None
    cache: bool = False
    cache_days: float = 30.0


@dataclass(frozen=True)
class Config:
    models: dict[str, Model]
    routes: dict[str, Route]
    baseline: str
    project: str = "default"
    database: str = "thrift.db"
    usd_per_day: float | None = None
    usd_per_month: float | None = None


def _build(kind: type, name: str, data: dict[str, Any], label: str) -> Any:
    data = {k: tuple(v) if isinstance(v, list) else v for k, v in data.items()}
    try:
        return kind(name=name, **data)
    except TypeError as e:
        raise ConfigError(f"{label} '{name}': {str(e).split('__init__() ')[-1]}") from None


def parse_config(data: dict[str, Any]) -> Config:
    known = {"project", "database", "baseline", "budget", "models", "routes"}
    if extra := set(data) - known:
        raise ConfigError(f"unknown settings: {', '.join(sorted(extra))}")
    models = {n: _build(Model, n, m, "model") for n, m in data.get("models", {}).items()}
    routes = {n: _build(Route, n, r, "route") for n, r in data.get("routes", {}).items()}
    if not models or not routes:
        raise ConfigError("at least one model and one route are needed")

    for m in models.values():
        if m.provider not in PROVIDERS:
            raise ConfigError(f"model '{m.name}': provider must be one of {', '.join(PROVIDERS)}")
        if min(m.input, m.output, m.cached or 0, m.cache_write or 0) < 0:
            raise ConfigError(f"model '{m.name}': prices cannot be negative")
    for r in routes.values():
        if not r.steps:
            raise ConfigError(f"route '{r.name}': steps is empty")
        for s in r.steps:
            if s not in models:
                raise ConfigError(f"route '{r.name}': no model named '{s}'")
        for t in r.trim:
            if t not in TRIMMERS:
                raise ConfigError(f"route '{r.name}': no trimmer named '{t}'")
        for c in r.checks:
            if c.get("type") not in CHECKS:
                raise ConfigError(f"route '{r.name}': no check named '{c.get('type')}'")
        if r.keep_turns is not None and r.keep_turns < 1:
            raise ConfigError(f"route '{r.name}': keep_turns must be at least 1")

    baseline = data.get("baseline", "")
    if baseline not in models:
        raise ConfigError("baseline must name the model you would use for everything")
    budget = data.get("budget", {})
    if extra := set(budget) - {"usd_per_day", "usd_per_month"}:
        raise ConfigError(f"unknown budget settings: {', '.join(sorted(extra))}")
    return Config(
        models=models,
        routes=routes,
        baseline=baseline,
        project=data.get("project", "default"),
        database=data.get("database", "thrift.db"),
        **budget,
    )


def load_config(path: str | Path = "thrift.toml") -> Config:
    """Read the file. A relative database path is taken from the folder of the file."""
    path = Path(path)
    with path.open("rb") as f:
        data = tomllib.load(f)
    data["database"] = str(path.resolve().parent / data.get("database", "thrift.db"))
    return parse_config(data)


def load_env(path: str | Path = ".env") -> None:
    """Add the keys of a .env file to the environment. Values that are already set win."""
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, sep, value = line.strip().partition("=")
        value = value.strip().strip("\"'")
        if sep and value and not name.startswith("#"):
            os.environ.setdefault(name.strip(), value)
