"""Make real reports with four model setups. THIS COSTS MONEY, at most --limit dollars.

Plan: docs/live_test.md

    python benchmarks/live_agent.py --env ../pico-extract-llm/.env --out outputs/live

Run it in the environment of the Medical Research Agent, with this package installed there. The agent is not
changed: its steps get a model that points at a token-thrift server started here. The key is read from --env
and is never printed. Finished reports are kept, so the same command continues after a stop.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import threading
from dataclasses import replace
from pathlib import Path

from token_thrift import Thrift, load_config
from token_thrift.config import Route, load_env
from token_thrift.server import make_server

HERE = Path(__file__).parent
QUESTIONS = [
    "Does metformin reduce cardiovascular events in adults with type 2 diabetes?",
    "Is cognitive behavioural therapy effective for chronic insomnia in adults?",
    "Do probiotics prevent antibiotic-associated diarrhoea in children?",
    "Does corneal cross-linking slow the progression of keratoconus?",
    "Does early physiotherapy improve recovery after total knee replacement?",
]
SETUPS = {
    "sol": ("sol", "sol"),
    "mix": ("luna", "sol"),
    "luna": ("luna", "luna"),
    "groq": ("groq-120b", "groq-120b"),
}
STEPS = ("question", "extract", "appraise", "compare", "report")
SECTIONS = ["evidence_summary", "clinical_implications", "limitations", "future_directions"]
MAX_STUDIES = 5


def routes() -> dict[str, Route]:
    """One route per setup and step, so that the ledger shows the cost of each."""
    out = {}
    for setup, (small, writer) in SETUPS.items():
        for step in STEPS:
            name = f"{setup}.{step}"
            if step == "report":
                out[name] = Route(name, (writer, writer), checks=({"type": "filled", "fields": SECTIONS},))
            else:
                out[name] = Route(name, (small,), checks=({"type": "json"},))
    return out


def connect(url: str):
    """Give every step of the agent a model on our server. Returns a function that picks the setup."""
    from langchain_openai import ChatOpenAI
    from medical_research_agent.agents import (
        evidence_evaluator,
        paper_reader,
        query_understanding,
        study_comparator,
        summary,
    )

    modules = dict(
        zip(
            STEPS,
            (query_understanding, paper_reader, evidence_evaluator, study_comparator, summary),
            strict=True,
        )
    )

    def use(setup: str) -> None:
        for step, module in modules.items():
            model = ChatOpenAI(
                base_url=url, api_key="local", model=f"{setup}.{step}", timeout=600, max_retries=0
            )
            module.get_chat_model = lambda *a, _m=model, **k: _m

    return use


async def search(question: str):
    """The studies for one question. The search terms come from the mix setup."""
    from medical_research_agent.agents.pubmed_search import PubMedSearchAgent
    from medical_research_agent.agents.query_understanding import QueryUnderstandingAgent
    from medical_research_agent.models.query import SearchFilters
    from medical_research_agent.models.state import ResearchState

    state = ResearchState(question=question, filters=SearchFilters(max_papers=MAX_STUDIES))
    for agent in (QueryUnderstandingAgent(), PubMedSearchAgent()):
        update = await agent.run(state)
        state = state.model_copy(update=update)
    return state


async def write(state, setup: str) -> tuple[object, list[str]]:
    from medical_research_agent.agents.evidence_evaluator import EvidenceEvaluatorAgent
    from medical_research_agent.agents.paper_reader import PaperReaderAgent
    from medical_research_agent.agents.query_understanding import QueryUnderstandingAgent
    from medical_research_agent.agents.study_comparator import StudyComparatorAgent
    from medical_research_agent.agents.summary import SummaryAgent

    warnings: list[str] = []
    if setup != "mix":  # the mix paid for its search terms in `search`
        await QueryUnderstandingAgent().run(state)
    for agent in (PaperReaderAgent(), EvidenceEvaluatorAgent(), StudyComparatorAgent(), SummaryAgent()):
        update = dict(await agent.run(state))
        warnings += update.pop("errors", [])
        state = state.model_copy(update=update)
    return state.report, warnings


async def run(use, thrift: Thrift, out: Path, questions: list[str]) -> None:
    from medical_research_agent.models.state import ResearchState

    for n, question in enumerate(questions, 1):
        saved = out / f"q{n}_studies.json"
        use("mix")
        if saved.exists():
            state = ResearchState.model_validate_json(saved.read_text(encoding="utf-8"))
        else:
            state = await search(question)
            if not state.studies:
                raise SystemExit(f"STOP: PubMed returned no studies for question {n}")
            saved.write_text(state.model_dump_json(indent=1), encoding="utf-8")
        for setup in SETUPS:
            path = out / f"q{n}_{setup}.json"
            if path.exists():
                continue
            use(setup)
            report, warnings = await write(state, setup)
            done = {"question": question, "setup": setup, "warnings": warnings}
            done["report"] = report.model_dump(mode="json")
            path.write_text(json.dumps(done, ensure_ascii=False, indent=1), encoding="utf-8")
            spent = thrift.ledger.summary()["cost"]
            print(f"question {n}, {setup}: {len(warnings)} warnings, ${spent:.4f} so far", flush=True)


def blind(out: Path, count: int) -> None:
    """Copies for reading, in random order and without the name of the setup."""
    done = sum(all((out / f"q{n}_{s}.json").exists() for s in SETUPS) for n in range(1, count + 1))
    old = out / "blind_key.json"
    if old.exists() and len(json.loads(old.read_text(encoding="utf-8"))) == done * len(SETUPS):
        return  # keep the order that was already read
    folder = out / "blind"
    folder.mkdir(exist_ok=True)
    key, rng = {}, random.Random()
    for n in range(1, count + 1):
        files = [out / f"q{n}_{s}.json" for s in SETUPS]
        if not all(f.exists() for f in files):
            continue
        rng.shuffle(files)
        for letter, f in zip("ABCD", files, strict=True):
            r = json.loads(f.read_text(encoding="utf-8"))["report"]
            c = r.get("comparison") or {}
            text = [r["markdown"].split("## References")[0], "## Comparison"]
            for part in ("agreements", "disagreements", "trends"):
                text += [f"{part}:", *[f"- {x}" for x in c.get(part) or []]]
            text += ["", "## Extracted", json.dumps(r["extracted"], ensure_ascii=False, indent=1)]
            (folder / f"q{n}_{letter}.md").write_text("\n".join(text), encoding="utf-8")
            key[f"q{n}_{letter}"] = f.stem.split("_")[1]
    (out / "blind_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--env", type=Path, required=True, help="the .env file with OPENAI_API_KEY and GROQ_API_KEY"
    )
    ap.add_argument("--out", type=Path, default=Path("outputs/live"))
    ap.add_argument("--limit", type=float, default=1.0, help="US dollars for everything in this folder")
    ap.add_argument("--questions", type=int, default=len(QUESTIONS))
    args = ap.parse_args()

    load_env(args.env)
    args.out.mkdir(parents=True, exist_ok=True)
    config = load_config(HERE.parent / "examples" / "thrift.toml")
    config = replace(
        config,
        routes=routes(),
        database=str(args.out / "live.db"),
        usd_per_day=None,
        usd_per_month=args.limit,
    )
    thrift = Thrift(config)
    server = make_server(thrift, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    use = connect(f"http://127.0.0.1:{server.server_port}/v1")
    try:
        asyncio.run(run(use, thrift, args.out, QUESTIONS[: args.questions]))
    finally:
        blind(args.out, args.questions)
        summary = thrift.ledger.summary()
        (args.out / "cost.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(f"total ${summary['cost']:.4f} of ${args.limit:.2f}")
        server.shutdown()
        thrift.close()


if __name__ == "__main__":
    main()
