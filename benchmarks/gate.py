"""Do the checks of the `extract` route catch the weak answers of the fine-tuned local model?

    python benchmarks/gate.py --repo ../pico-extract-llm

Needs the private answers and labels of that project, so only the numbers are published (docs/results.md).
Uses the validation split, never the test split.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from token_thrift import load_config
from token_thrift.checks import run_checks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--labels", type=Path, help="default: data/processed/val.jsonl in the repo")
    ap.add_argument("--answers", type=Path, help="default: outputs/phase6/local_val.jsonl in the repo")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from pico_extract.evaluation.scoring import metrics, score_document

    def rows(path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    checks = load_config(Path(__file__).parents[1] / "examples" / "thrift.toml").routes["extract"].checks
    answers = {r["pmid"]: r for r in rows(args.answers or args.repo / "outputs/phase6/local_val.jsonl")}
    groups: dict[str, list[Counter]] = {"all": [], "kept": [], "passed on": []}
    reasons: Counter[str] = Counter()
    for r in rows(args.labels or args.repo / "data/processed/val.jsonl"):
        a = answers[r["pmid"]]
        problems = ["cut off"] if a["finish"] == "length" else []
        problems += run_checks(checks, a["output"], r["text"])
        reasons.update(p.split(":")[0] for p in problems)
        counts = score_document(r, a["output"])[0]
        groups["all"].append(counts)
        groups["passed on" if problems else "kept"].append(counts)
    for name, docs in groups.items():
        c = sum(docs, Counter())
        print(
            f"{name}: {len(docs)} abstracts, mean field F1 {metrics(c)['mean_field_f1']:.3f}, "
            f"control group missed in {c['control.missed']} of {c['control.ref_filled']}"
        )
    print("reasons:", dict(reasons))


if __name__ == "__main__":
    main()
