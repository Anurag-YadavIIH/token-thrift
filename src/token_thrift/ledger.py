"""One SQLite file with the budget, the saved answers and a row per model call.

Prompts are never stored. An answer is stored only on routes that turn the cache on.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any

from token_thrift.config import Config, Usage

_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY, at REAL NOT NULL, project TEXT NOT NULL, task TEXT NOT NULL,
    model TEXT NOT NULL, status TEXT NOT NULL, cost REAL NOT NULL,
    input INTEGER DEFAULT 0, output INTEGER DEFAULT 0, cached INTEGER DEFAULT 0,
    seconds REAL DEFAULT 0, problems TEXT DEFAULT '');
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY, at REAL NOT NULL, project TEXT NOT NULL, task TEXT NOT NULL,
    model TEXT NOT NULL, source TEXT NOT NULL, ok INTEGER NOT NULL, tries INTEGER NOT NULL,
    cost REAL NOT NULL, baseline REAL NOT NULL, trimmed INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, at REAL NOT NULL, value TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS calls_at ON calls (at);
"""


class BudgetExceeded(RuntimeError):
    """The next call could go over the budget, so it was not made."""


class Ledger:
    def __init__(self, config: Config) -> None:
        self.config = config
        # Held open because SQLite cleans up, slowly, each time the last connection closes.
        self._open = sqlite3.connect(config.database, timeout=30, check_same_thread=False)
        self._open.execute("PRAGMA journal_mode = WAL")
        self._open.executescript(_SCHEMA)

    def close(self) -> None:
        self._open.close()

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.config.database, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA synchronous = NORMAL")
        try:
            yield db
        finally:
            db.close()

    # Budget: the worst possible price of a call is written down before the call, and corrected after it.
    # Calls running at the same time, also in other processes, therefore cannot go over the limit together.
    def hold(self, task: str, model: str, worst: float) -> int:
        now = datetime.now().astimezone()
        day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        limits = [
            ("day", self.config.usd_per_day, day.timestamp()),
            ("month", self.config.usd_per_month, day.replace(day=1).timestamp()),
        ]
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            for name, limit, since in limits:
                if limit is None or worst == 0:
                    continue
                spent = db.execute("SELECT COALESCE(SUM(cost), 0) FROM calls WHERE at >= ?", (since,))
                used = spent.fetchone()[0]
                if used + worst > limit:
                    db.execute("ROLLBACK")
                    raise BudgetExceeded(
                        f"{model} could cost ${worst:.4f}, and ${used:.4f} of ${limit:.2f} per {name} is used"
                    )
            row = db.execute(
                "INSERT INTO calls (at, project, task, model, status, cost)"
                " VALUES (?, ?, ?, ?, 'running', ?)",
                (now.timestamp(), self.config.project, task, model, worst),
            )
            db.execute("COMMIT")
            return row.lastrowid or 0

    def settle(
        self, call: int, status: str, cost: float, usage: Usage, seconds: float, problems: list[str]
    ) -> None:
        with self._db() as db:
            db.execute(
                "UPDATE calls SET status=?, cost=?, input=?, output=?, cached=?, seconds=?, problems=?"
                " WHERE id=?",
                (status, cost, usage.input, usage.output, usage.cached, seconds, "; ".join(problems), call),
            )

    def unclear(self, call: int, seconds: float) -> None:
        """No reply came, but the provider may still charge: the worst price stays in the budget."""
        with self._db() as db:
            db.execute("UPDATE calls SET status='unclear', seconds=? WHERE id=?", (seconds, call))

    def request(
        self,
        task: str,
        model: str,
        source: str,
        ok: bool,
        tries: int,
        cost: float,
        baseline: float,
        trimmed: int,
    ) -> None:
        with self._db() as db:
            db.execute(
                "INSERT INTO requests (at, project, task, model, source, ok, tries, cost, baseline, trimmed)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (time.time(), self.config.project, task, model, source, ok, tries, cost, baseline, trimmed),
            )

    def saved_answer(self, key: str, days: float) -> dict[str, Any] | None:
        with self._db() as db:
            row = db.execute(
                "SELECT value FROM answers WHERE key=? AND at >= ?", (key, time.time() - days * 86400)
            ).fetchone()
        return json.loads(row["value"]) if row else None

    def save_answer(self, key: str, value: dict[str, Any]) -> None:
        with self._db() as db:
            db.execute(
                "INSERT OR REPLACE INTO answers VALUES (?, ?, ?)",
                (key, time.time(), json.dumps(value, ensure_ascii=False)),
            )

    def forget_answers(self) -> int:
        with self._db() as db:
            return db.execute("DELETE FROM answers").rowcount

    def summary(self, days: float | None = None) -> dict[str, Any]:
        since = time.time() - days * 86400 if days else 0
        with self._db() as db:
            tasks = db.execute(
                "SELECT task, COUNT(*) AS requests, SUM(source='cache') AS from_cache,"
                " SUM(tries > 1) AS escalated,"
                " SUM(NOT ok) AS failed_checks, SUM(cost) AS cost, SUM(baseline) AS baseline,"
                " SUM(trimmed) AS trimmed FROM requests WHERE at >= ? GROUP BY task ORDER BY baseline DESC",
                (since,),
            ).fetchall()
            models = db.execute(
                "SELECT model, COUNT(*) AS calls, SUM(input) AS input, SUM(cached) AS cached,"
                " SUM(output) AS output, SUM(cost) AS cost, SUM(status='rejected') AS rejected,"
                " SUM(status IN ('error', 'unclear')) AS errors"
                " FROM calls WHERE at >= ? GROUP BY model ORDER BY cost DESC, calls DESC",
                (since,),
            ).fetchall()
        return {
            "baseline_model": self.config.baseline,
            "tasks": [dict(r) for r in tasks],
            "models": [dict(r) for r in models],
            # From the calls, so that a request that ended without an answer is counted too.
            "cost": sum(r["cost"] for r in models),
            "baseline": sum(r["baseline"] for r in tasks),
        }
