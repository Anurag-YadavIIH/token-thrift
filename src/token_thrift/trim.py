"""Make a prompt shorter before it is sent.

`whitespace`, `json` and `repeats` keep the content. `keep_turns` drops old turns, so it is a separate
setting that a route has to ask for. Trim nothing on a route whose first model was fine-tuned on an exact
prompt.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable

Message = dict
_FENCE = re.compile(r"```json\s*\n(.*?)\n```", re.DOTALL)
MIN_REPEAT = 200  # characters; shorter paragraphs may be repeated on purpose


def _whitespace(text: str, seen: set[str]) -> str:
    """Trailing spaces and runs of blank lines. Indentation stays, because code needs it."""
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+(?=\n|$)", "", text)).strip("\n")


def _compact(text: str) -> str:
    try:
        return json.dumps(json.loads(text), ensure_ascii=False, separators=(",", ":"))
    except ValueError:
        return text


def _json(text: str, seen: set[str]) -> str:
    """Indented JSON, as a whole message or in a ```json block, on one line."""
    if text.lstrip().startswith(("{", "[")):
        return _compact(text)
    return _FENCE.sub(lambda m: f"```json\n{_compact(m.group(1))}\n```", text)


def _repeats(text: str, seen: set[str]) -> str:
    """A long paragraph that was already sent word for word is replaced by a short pointer."""
    parts = []
    for p in text.split("\n\n"):
        key = p.strip()
        if len(key) >= MIN_REPEAT and key in seen:
            p = "[same paragraph as above]"
        elif len(key) >= MIN_REPEAT:
            seen.add(key)
        parts.append(p)
    return "\n\n".join(parts)


TRIMMERS: dict[str, Callable[[str, set[str]], str]] = {
    "whitespace": _whitespace,
    "json": _json,
    "repeats": _repeats,
}


def keep_last_turns(messages: list[Message], turns: int) -> list[Message]:
    """The instructions and the last N user turns with everything that followed them."""
    head = [m for m in messages if m["role"] in ("system", "developer")]
    rest = [m for m in messages if m["role"] not in ("system", "developer")]
    starts = [i for i, m in enumerate(rest) if m["role"] == "user"]
    return head + (rest[starts[-turns] :] if len(starts) > turns else rest)


def trim(messages: list[Message], names: tuple[str, ...], keep_turns: int | None = None) -> list[Message]:
    if keep_turns is not None:
        messages = keep_last_turns(messages, keep_turns)
    out = []
    seen: dict[str, set[str]] = {n: set() for n in names}
    for m in messages:
        text = m.get("content")
        if isinstance(text, str):
            for n in names:
                text = TRIMMERS[n](text, seen[n])
            m = {**m, "content": text}
        out.append(m)
    return out


def size(messages: list[Message]) -> int:
    """Characters of everything that is sent, including tool calls."""
    return sum(
        len(json.dumps({k: v for k, v in m.items() if k != "role"}, ensure_ascii=False)) for m in messages
    )
