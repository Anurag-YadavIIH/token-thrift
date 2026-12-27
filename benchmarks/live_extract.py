"""Send validation abstracts through the `extract` route with the real local model. Plan: docs/live_test.md

    python benchmarks/live_extract.py --repo ../pico-extract-llm --out outputs/live

Answers that fail a check go to the paid model, about $0.0003 each. Uses the same budget as live_agent.py.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

from token_thrift import Thrift, load_config
from token_thrift.config import load_env


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/live"))
    ap.add_argument("--limit", type=float, default=1.0)
    ap.add_argument("--config", type=Path, default=Path(__file__).parents[1] / "examples" / "thrift.toml")
    ap.add_argument("--count", type=int, default=20)
    args = ap.parse_args()

    def rows(path: str) -> list[dict]:
        return [json.loads(line) for line in (args.repo / path).read_text(encoding="utf-8").splitlines()]

    load_env(args.repo / ".env")
    args.out.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    extract = replace(config.routes["extract"], cache=False)
    config = replace(
        config,
        routes={"extract": extract},
        database=str(args.out / "live.db"),
        usd_per_day=None,
        usd_per_month=args.limit,
    )
    earlier = {r["pmid"]: r["output"] for r in rows("outputs/phase6/local_val.jsonl")}
    thrift, seen = Thrift(config), Counter()
    for r in rows("outputs/phase4/kaggle_upload/val_zero_shot.jsonl")[: args.count]:
        a = thrift.ask("extract", r["messages"])
        seen[a.model] += 1
        if a.model == "pico-local":
            seen["same as before" if a.text == earlier[r["pmid"]] else "different"] += 1
        print(r["pmid"], a.model, a.ok, "; ".join(a.problems), flush=True)
    print(dict(seen), f"total ${thrift.ledger.summary()['cost']:.4f}")
    thrift.close()


if __name__ == "__main__":
    main()
