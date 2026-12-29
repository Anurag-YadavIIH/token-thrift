"""What would 100 reports cost with different model mixes? Calls no model and costs nothing.

    python benchmarks/replay.py
    python benchmarks/replay.py --html replay.html      # also the spending page of the mix

The requests go through the real router, budget and ledger. Only the network is replaced: it returns the
token counts of workload.json. So the prices are exact for these counts, and say nothing about quality.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

import httpx

from token_thrift import Config, Thrift, load_config
from token_thrift.config import Route
from token_thrift.report import as_html

HERE = Path(__file__).parent
REPORTS = 100
PASSED_ON = 0.20  # share of local answers that fail the checks, measured by gate.py
SMALL = ("search", "extract", "appraise", "compare")


def network(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/api/generate":
        return httpx.Response(200, json={})
    body = json.loads(request.content)
    job = json.loads(body["messages"][-1]["content"])
    if request.url.path == "/api/chat":
        text = "bad" if job["hard"] else "{}"
        return httpx.Response(
            200,
            json={
                "message": {"content": text},
                "prompt_eval_count": job["input"],
                "eval_count": job["output"],
                "done_reason": "stop",
            },
        )
    usage = {"prompt_tokens": job["input"], "completion_tokens": job["output"]}
    choice = {"message": {"role": "assistant", "content": "{}"}, "finish_reason": "stop"}
    return httpx.Response(200, json={"choices": [choice], "usage": usage})


def run(
    config: Config,
    steps: dict[str, tuple[str, ...]],
    work: dict,
    asked_again: float = 0.0,
    html: Path | None = None,
) -> float:
    """Dollars for all reports. `asked_again` is the share of reports that repeat an earlier question."""
    routes = {t: Route(t, s, checks=({"type": "json"},), cache=True) for t, s in steps.items()}
    with tempfile.TemporaryDirectory() as folder:
        c = replace(config, routes=routes, database=f"{folder}/t.db", usd_per_day=None, usd_per_month=None)
        thrift = Thrift(c, httpx.Client(transport=httpx.MockTransport(network)))
        different = round(REPORTS * (1 - asked_again))
        for n in range(REPORTS):
            report = n % different
            for task, w in work.items():
                for i in range(w["calls"]):
                    number = report * w["calls"] + i
                    job = {
                        "id": number,
                        "input": round(w["input"] / w["calls"]),
                        "output": round(w["output"] / w["calls"]),
                        "hard": int((number + 1) * PASSED_ON) > int(number * PASSED_ON),
                    }
                    thrift.ask(task, [{"role": "user", "content": json.dumps(job)}])
        summary = thrift.ledger.summary()
        thrift.close()
        if html:
            html.write_text(as_html(summary), encoding="utf-8")
        return summary["cost"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Price model mixes without calling a model.")
    ap.add_argument("--html", type=Path, help="write the spending page of the mix with repeated questions")
    args = ap.parse_args()
    os.environ.update(OPENAI_API_KEY="none", GROQ_API_KEY="none")  # nothing leaves the computer
    config = load_config(HERE.parent / "examples" / "thrift.toml")
    work = json.loads((HERE / "workload.json").read_text(encoding="utf-8"))
    hosted, local = work["hosted_extraction"], work["local_extraction"]
    everywhere = {m: dict.fromkeys(hosted, (m,)) for m in ("sol", "groq-120b", "luna")}
    mix = {**dict.fromkeys(SMALL, ("luna",)), "report": ("sol",)}
    with_local = {**mix, "extract": ("pico-local", "luna")}
    facts = {"extract": {"calls": 100, "input": 62_500, "output": 20_300}}  # 100 abstracts, so 10,000 in all

    rows = [
        ("sol for everything", run(config, everywhere["sol"], hosted)),
        ("groq-120b for everything, paid plan", run(config, everywhere["groq-120b"], hosted)),
        ("luna for everything", run(config, everywhere["luna"], hosted)),
        ("mix: luna, and sol for the report", run(config, mix, hosted)),
        ("mix, and 1 in 5 questions asked again", run(config, mix, hosted, 0.2, args.html)),
        ("mix, with the local model for extraction", run(config, with_local, local)),
    ]
    print(f"{REPORTS} reports")
    for name, cost in rows:
        print(f"  {name:42} ${cost:6.2f}  {100 * (1 - cost / rows[0][1]):4.0f}% less")
    print("10,000 abstracts, only the facts the local model was trained for")
    first = None
    for name, steps in (("sol", ("sol",)), ("luna", ("luna",)), ("local, then luna", ("pico-local", "luna"))):
        cost = run(config, {"extract": steps}, facts)
        first = first or cost
        print(f"  {name:42} ${cost:6.2f}  {100 * (1 - cost / first):4.0f}% less")


if __name__ == "__main__":
    main()
