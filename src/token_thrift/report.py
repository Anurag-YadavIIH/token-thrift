"""The ledger as text or as one HTML page."""

from __future__ import annotations

from html import escape
from typing import Any


def _percent(cost: float, baseline: float) -> str:
    return f"{100 * (1 - cost / baseline):.0f}%" if baseline else "-"


def _tables(s: dict[str, Any]) -> list[tuple[str, list[str], list[list[str]]]]:
    tasks = [
        [
            t["task"],
            f"{t['requests']:,}",
            f"{t['from_cache']:,}",
            f"{t['escalated']:,}",
            f"{t['failed_checks']:,}",
            f"{t['trimmed']:,}",
            f"${t['cost']:.4f}",
            f"${t['baseline']:.4f}",
            _percent(t["cost"], t["baseline"]),
        ]
        for t in s["tasks"]
    ]
    models = [
        [
            m["model"],
            f"{m['calls']:,}",
            f"{m['rejected']:,}",
            f"{m['errors']:,}",
            f"{m['input']:,}",
            f"{m['cached']:,}",
            f"{m['output']:,}",
            f"${m['cost']:.4f}",
        ]
        for m in s["models"]
    ]
    return [
        (
            "By task",
            [
                "Task",
                "Requests",
                "From cache",
                "Escalated",
                "Failed checks",
                "Tokens trimmed",
                "Cost",
                "Baseline",
                "Saved",
            ],
            tasks,
        ),
        (
            "By model",
            ["Model", "Calls", "Rejected", "Errors", "Input", "Cached input", "Output", "Cost"],
            models,
        ),
    ]


def _headline(s: dict[str, Any]) -> str:
    return (
        f"Spent ${s['cost']:.4f}. The same answers from {s['baseline_model']} alone: "
        f"about ${s['baseline']:.4f}. "
        f"Saved: {_percent(s['cost'], s['baseline'])}."
    )


NOTE = (
    "The baseline is an estimate: the tokens of the answers that were used, at the baseline "
    "model's full price. "
    "Another model counts tokens a little differently and may write longer or shorter answers. "
    "Local models count as free; electricity is not included."
)


def as_text(s: dict[str, Any]) -> str:
    lines = [_headline(s)]
    for title, head, rows in _tables(s):
        widths = [max(len(r[i]) for r in [head, *rows]) for i in range(len(head))]
        lines += ["", title]
        for r in [head, *rows]:
            lines.append(
                "  ".join(
                    c.ljust(w) if i == 0 else c.rjust(w)
                    for i, (c, w) in enumerate(zip(r, widths, strict=True))
                ).rstrip()
            )
    return "\n".join([*lines, "", NOTE])


def as_html(s: dict[str, Any]) -> str:
    body = f"<h1>LLM spending</h1><p class=lead>{escape(_headline(s))}</p>"
    for title, head, rows in _tables(s):
        cells = "".join(f"<th>{escape(h)}</th>" for h in head)
        trs = "".join("<tr>" + "".join(f"<td>{escape(c)}</td>" for c in r) + "</tr>" for r in rows)
        body += f"<h2>{title}</h2><div class=scroll><table><tr>{cells}</tr>{trs}</table></div>"
    return (
        "<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width'>"
        "<title>LLM spending</title><style>:root{color-scheme:light dark}"
        "body{font:16px/1.5 system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem}"
        ".lead{font-size:1.2rem}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%}"
        "th,td{padding:.45rem .7rem;text-align:right;border-bottom:1px solid #8884;white-space:nowrap}"
        "th:first-child,td:first-child{text-align:left}td{font-variant-numeric:tabular-nums}</style>"
        f"<body>{body}<p><small>{escape(NOTE)}</small></p></body></html>"
    )
