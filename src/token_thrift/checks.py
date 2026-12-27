"""Cheap rules that decide whether an answer is good enough to keep. No model is asked.

A check gets the answer and the last user message, and returns what is wrong, or None.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any


def _parse(answer: str) -> Any:
    try:
        return json.loads(answer)
    except ValueError:
        return None


def _values(data: dict, field: str) -> list[str]:
    v = data.get(field)
    return [str(x) for x in (v if isinstance(v, list) else [v]) if x not in (None, "")]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _has_phrase(phrase: str, text: str) -> bool:
    """Is the phrase in the text as whole words? 'pain' is not found in 'Spain'."""
    p = _norm(phrase)
    left = r"(?<!\w)" if re.match(r"\w", p) else ""
    right = r"(?!\w)" if re.search(r"\w$", p) else ""
    return re.search(left + re.escape(p) + right, _norm(text)) is not None


def is_json(answer: str, source: str) -> str | None:
    return None if isinstance(_parse(answer), dict) else "not a JSON object"


def filled(answer: str, source: str, fields: list[str]) -> str | None:
    """These fields must not be blank."""
    data = _parse(answer)
    if not isinstance(data, dict):
        return "not a JSON object"
    blank = [f for f in fields if not any(v.strip() for v in _values(data, f))]
    return f"blank: {', '.join(blank)}" if blank else None


def quoted(answer: str, source: str, fields: list[str]) -> str | None:
    """Every phrase in these fields must be in the source text word for word."""
    data = _parse(answer)
    if not isinstance(data, dict):
        return "not a JSON object"
    bad = [f for f in fields if any(not _has_phrase(v, source) for v in _values(data, f))]
    return f"not in the source: {', '.join(bad)}" if bad else None


def mentioned(answer: str, source: str, field: str, words: list[str]) -> str | None:
    """The field is blank although the source uses one of these words, so something was probably missed."""
    data = _parse(answer)
    if not isinstance(data, dict):
        return "not a JSON object"
    if not _values(data, field) and any(_has_phrase(w, source) for w in words):
        return f"probably missed: {field}"
    return None


def min_chars(answer: str, source: str, chars: int) -> str | None:
    return None if len(answer.strip()) >= chars else f"shorter than {chars} characters"


CHECKS: dict[str, Callable[..., str | None]] = {
    "json": is_json,
    "filled": filled,
    "quoted": quoted,
    "mentioned": mentioned,
    "min_chars": min_chars,
}


def run_checks(checks: tuple[dict[str, Any], ...], answer: str, source: str) -> list[str]:
    problems = []
    for c in checks:
        args = {k: v for k, v in c.items() if k != "type"}
        if (p := CHECKS[c["type"]](answer, source, **args)) and p not in problems:
            problems.append(p)
    return problems
