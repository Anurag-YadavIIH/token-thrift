"""thrift check | serve | ask | report | forget"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path

from token_thrift.config import ConfigError, load_config, load_env
from token_thrift.ledger import BudgetExceeded
from token_thrift.report import as_html, as_text
from token_thrift.router import NoAnswer, Thrift
from token_thrift.server import make_server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="thrift", description="Cheapest model first, checked answers.")
    ap.add_argument("--config", default="thrift.toml")
    ap.add_argument(
        "--env", type=Path, help="the file with your keys; default: .env next to the configuration"
    )
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="read the configuration and show the routes; calls no model")
    serve = sub.add_parser("serve", help="start the local OpenAI-style address")
    serve.add_argument("--port", type=int, default=8484)
    ask = sub.add_parser("ask", help="send one question by a route")
    ask.add_argument("task")
    ask.add_argument("question", help="the question, or - to read it from standard input")
    ask.add_argument("--system", type=Path, help="a text file with the instructions")
    report = sub.add_parser("report", help="show what was spent and saved")
    report.add_argument("--days", type=float)
    report.add_argument("--html", type=Path, help="write a web page instead")
    sub.add_parser("forget", help="delete all saved answers")
    args = ap.parse_args(argv)

    try:
        config = load_config(args.config)
    except (OSError, ConfigError, ValueError) as e:
        print(f"{args.config}: {e}", file=sys.stderr)
        return 2
    load_env(args.env or Path(args.config).resolve().parent / ".env")

    if args.command == "check":
        for r in config.routes.values():
            checks = ", ".join(c["type"] for c in r.checks) or "none"
            print(
                f"{r.name}: {' then '.join(r.steps)} | checks: {checks} | cache: {'on' if r.cache else 'off'}"
            )
        return 0

    thrift = Thrift(config)
    if args.command == "serve":
        with make_server(thrift, args.port) as server:
            print(
                f"http://127.0.0.1:{args.port}/v1 (use a route name as the model). Ctrl+C stops it.",
                flush=True,
            )
            with contextlib.suppress(KeyboardInterrupt):
                server.serve_forever()
    elif args.command == "ask":
        question = sys.stdin.read() if args.question == "-" else args.question
        messages = [{"role": "user", "content": question}]
        if args.system:
            messages.insert(0, {"role": "system", "content": args.system.read_text(encoding="utf-8")})
        if args.task not in config.routes:
            print(f"no route '{args.task}'. Routes: {', '.join(config.routes)}", file=sys.stderr)
            return 2
        try:
            r = thrift.ask(args.task, messages)
        except (BudgetExceeded, NoAnswer) as e:
            print(e, file=sys.stderr)
            return 1
        print(r.text)
        note = f"{r.model} ({r.source}), ${r.cost:.6f} instead of about ${r.baseline:.6f}"
        print("; ".join([note, *r.problems]), file=sys.stderr)
        return 0 if r.ok else 1
    elif args.command == "report":
        s = thrift.ledger.summary(args.days)
        if args.html:
            args.html.write_text(as_html(s), encoding="utf-8")
            print(args.html)
        else:
            print(as_text(s))
    elif args.command == "forget":
        print(f"{thrift.ledger.forget_answers()} saved answers deleted")
    return 0
