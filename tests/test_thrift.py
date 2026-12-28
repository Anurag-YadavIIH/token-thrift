from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from token_thrift import BudgetExceeded, NoAnswer, Thrift, load_config
from token_thrift.checks import run_checks
from token_thrift.cli import main
from token_thrift.config import ConfigError, Model, Usage, load_env, parse_config
from token_thrift.report import as_html, as_text
from token_thrift.server import make_server
from token_thrift.trim import size, trim

GOOD = json.dumps({"population": ["40 adults"], "control": ["placebo"]})
ABSTRACT = "We gave 40 adults a drug or placebo."


def settings(tmp_path: Path, **route) -> dict:
    return {
        "database": str(tmp_path / "t.db"),
        "baseline": "big",
        "models": {
            "local": {
                "provider": "ollama",
                "base_url": "http://local",
                "model": "l",
                "input": 0,
                "output": 0,
            },
            "small": {
                "provider": "openai",
                "base_url": "http://small/v1",
                "model": "s",
                "input": 1,
                "output": 2,
            },
            "big": {
                "provider": "openai",
                "base_url": "http://big/v1",
                "model": "b",
                "input": 10,
                "output": 20,
            },
        },
        "routes": {"t": {"steps": ["local", "small"], "checks": [{"type": "json"}], **route}},
    }


class Fake:
    """Stands in for the network. `answers` maps a host to a text, a status code or an exception."""

    def __init__(self, **answers) -> None:
        self.answers, self.sent = answers, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.sent.append((request.url.host, request.url.path, body, dict(request.headers)))
        a = self.answers.get(request.url.host, GOOD)
        a = a.pop(0) if isinstance(a, list) else a
        if isinstance(a, Exception):
            raise a
        if isinstance(a, int):
            return httpx.Response(a, text="failed")
        if request.url.host == "local":
            data = {
                "message": {"content": a},
                "prompt_eval_count": 100,
                "eval_count": 10,
                "done_reason": "stop",
            }
        else:
            message = a if isinstance(a, dict) else {"role": "assistant", "content": a}
            data = {
                "choices": [{"message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            }
        return httpx.Response(200, json=data)

    @property
    def hosts(self) -> list[str]:
        return [s[0] for s in self.sent]


def make(data: dict, fake: Fake) -> Thrift:
    return Thrift(parse_config(data), httpx.Client(transport=httpx.MockTransport(fake)))


def user(text: str = ABSTRACT) -> list[dict]:
    return [{"role": "user", "content": text}]


# Routing


def test_a_good_local_answer_is_free_and_ends_the_route(tmp_path):
    fake = Fake()
    r = make(settings(tmp_path), fake).ask("t", user())
    assert (r.model, r.ok, r.cost, r.tries, r.text) == ("local", True, 0, 1, GOOD)
    assert r.baseline == pytest.approx((100 * 10 + 10 * 20) / 1e6)
    assert fake.hosts == ["local"]


def test_a_bad_answer_goes_to_the_next_model(tmp_path):
    r = make(settings(tmp_path), Fake(local="sorry")).ask("t", user())
    assert (r.model, r.ok, r.tries) == ("small", True, 2)
    assert r.cost == pytest.approx((100 + 20) / 1e6)
    assert r.problems == ["local: not a JSON object"]


def test_a_model_that_is_down_is_skipped(tmp_path):
    r = make(settings(tmp_path), Fake(local=httpx.ConnectError("x"))).ask("t", user())
    assert r.model == "small" and "cannot connect" in r.problems[0]


def test_the_last_answer_is_returned_but_marked_when_none_passes(tmp_path):
    thrift = make(settings(tmp_path, cache=True), Fake(local="a", small="b"))
    r = thrift.ask("t", user())
    assert (r.text, r.ok) == ("b", False)
    assert len(r.problems) == 2
    assert thrift.ask("t", user()).source == "model"  # a bad answer is never cached


def test_no_answer_at_all_is_an_error(tmp_path):
    with pytest.raises(NoAnswer, match="HTTP 500"):
        make(settings(tmp_path), Fake(local=500, small=500)).ask("t", user())


def test_a_cut_off_answer_is_not_accepted(tmp_path):
    def reply(request):
        done = "length" if request.url.host == "local" else "stop"
        if request.url.host == "local":
            return httpx.Response(200, json={"message": {"content": GOOD}, "done_reason": done})
        return Fake()(request)

    thrift = Thrift(parse_config(settings(tmp_path)), httpx.Client(transport=httpx.MockTransport(reply)))
    r = thrift.ask("t", user())
    assert r.model == "small" and r.problems == ["local: cut off"]


def test_a_blank_section_is_written_again(tmp_path):
    checks = [{"type": "filled", "fields": ["a", "b"]}]
    fake = Fake(big=['{"a": "x", "b": ""}', '{"a": "x", "b": "y"}'])
    r = make(settings(tmp_path, steps=["big", "big"], checks=checks), fake).ask("t", user())
    assert r.ok and r.tries == 2 and r.problems == ["big: blank: b"]


# What is sent


def test_parameters_are_adapted_to_the_model(tmp_path, monkeypatch):
    data = settings(tmp_path, steps=["small"])
    data["models"]["small"] |= {
        "key_env": "K",
        "drop": ["temperature"],
        "params": {"reasoning_effort": "low"},
    }
    monkeypatch.setenv("K", "secret")
    fake = Fake()
    make(data, fake).ask("t", user(), temperature=0, max_tokens=50)
    _, path, body, headers = fake.sent[0]
    assert path == "/v1/chat/completions" and headers["authorization"] == "Bearer secret"
    assert body["max_completion_tokens"] == 50 and body["reasoning_effort"] == "low"
    assert not {"temperature", "max_tokens"} & set(body)


def test_ollama_gets_its_options_and_thinking_is_off(tmp_path):
    data = settings(tmp_path)
    data["models"]["local"]["params"] = {"options": {"num_ctx": 4096}}
    fake = Fake()
    make(data, fake).ask("t", user(), temperature=0)
    body = fake.sent[0][2]
    assert body["think"] is False
    assert body["options"] == {"num_ctx": 4096, "temperature": 0, "num_predict": 4096}


def test_a_missing_key_is_named_and_nothing_is_sent(tmp_path, monkeypatch):
    monkeypatch.delenv("K", raising=False)
    data = settings(tmp_path, steps=["small"])
    data["models"]["small"]["key_env"] = "K"
    fake = Fake()
    with pytest.raises(NoAnswer, match="K is not set"):
        make(data, fake).ask("t", user())
    assert fake.sent == []


def test_a_request_with_tools_skips_the_local_model_and_the_call_is_checked(tmp_path):
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"function": {"name": "f", "arguments": GOOD}}],
    }
    r = make(settings(tmp_path), Fake(small=message)).ask("t", user(), tools=[{"type": "function"}])
    assert r.model == "small" and r.ok and r.message == message


@pytest.mark.parametrize("max_wait, tries", [(60, 2), (10, 1)])
def test_a_short_rate_limit_is_waited_out(tmp_path, monkeypatch, max_wait, tries):
    waits, sent = [], []
    monkeypatch.setattr("token_thrift.providers.time.sleep", waits.append)
    data = settings(tmp_path, steps=["small"])
    data["models"]["small"]["max_wait"] = max_wait

    def reply(request):
        sent.append(request)
        return httpx.Response(429, headers={"retry-after": "30"}) if len(sent) == 1 else Fake()(request)

    thrift = Thrift(parse_config(data), httpx.Client(transport=httpx.MockTransport(reply)))
    if tries == 2:
        assert thrift.ask("t", user()).ok
    else:
        with pytest.raises(NoAnswer, match="429"):
            thrift.ask("t", user())
    assert len(sent) == tries and waits == [31.0] * (tries - 1)


def test_settings_for_requests_with_tools(tmp_path):
    data = settings(tmp_path, steps=["small"])
    data["models"]["small"] |= {"params": {"effort": "low"}, "tool_params": {"effort": "none"}}
    fake = Fake()
    thrift = make(data, fake)
    thrift.ask("t", user())
    thrift.ask("t", user(), tools=[{"type": "function"}])
    assert [s[2]["effort"] for s in fake.sent] == ["low", "none"]


def test_the_local_model_is_unloaded_now_and_then(tmp_path):
    data = settings(tmp_path)
    data["models"]["local"]["unload_every"] = 2
    fake = Fake()
    thrift = make(data, fake)
    for i in range(4):
        thrift.ask("t", user(str(i)))
    assert [s[1] for s in fake.sent].count("/api/generate") == 2


# Cache


def test_the_same_request_is_answered_once(tmp_path):
    fake = Fake()
    thrift = make(settings(tmp_path, steps=["small"], cache=True), fake)
    first, second = thrift.ask("t", user()), thrift.ask("t", user())
    assert (second.source, second.cost, second.text) == ("cache", 0, first.text)
    assert second.baseline == first.baseline and len(fake.sent) == 1


@pytest.mark.parametrize("change", ["prompt", "parameter", "route"])
def test_any_change_asks_again(tmp_path, change):
    fake = Fake()
    data = settings(tmp_path, steps=["small"], cache=True)
    make(data, fake).ask("t", user())
    if change == "route":
        data["routes"]["t"]["checks"] = []
    params = {"seed": 1} if change == "parameter" else {}
    r = make(data, fake).ask("t", user("other" if change == "prompt" else ABSTRACT), **params)
    assert r.source == "model"


def test_old_answers_expire_and_can_be_deleted(tmp_path, monkeypatch):
    # Windows clocks move in steps, so two calls can get the same time.
    monkeypatch.setattr("token_thrift.ledger.time.time", lambda: 1_800_000_000.0)
    fake = Fake()
    thrift = make(settings(tmp_path, cache=True, cache_days=0), fake)
    thrift.ask("t", user())
    assert thrift.ask("t", user()).source == "model"
    assert thrift.ledger.forget_answers() == 1


def test_prompts_are_never_stored_and_answers_only_with_the_cache(tmp_path):
    make(settings(tmp_path), Fake(local='{"x": "ANSWER-TEXT"}')).ask("t", user("PROMPT-TEXT"))
    stored = b"".join(p.read_bytes() for p in tmp_path.iterdir())
    assert b"PROMPT-TEXT" not in stored and b"ANSWER-TEXT" not in stored


# Budget


def test_a_call_that_could_break_the_budget_is_not_made(tmp_path):
    data = settings(tmp_path, steps=["big"]) | {"budget": {"usd_per_day": 0.01}}
    fake = Fake()
    with pytest.raises(BudgetExceeded):
        make(data, fake).ask("t", user())  # 4096 output tokens could cost $0.08
    assert fake.sent == []


def test_the_free_model_works_with_an_empty_budget(tmp_path):
    data = settings(tmp_path) | {"budget": {"usd_per_day": 0}}
    assert make(data, Fake()).ask("t", user()).model == "local"


def test_parallel_calls_cannot_go_over_together(tmp_path):
    data = settings(tmp_path, steps=["big"])
    data["models"]["big"]["max_output"] = 1000  # at most about $0.021 each
    data["budget"] = {"usd_per_month": 0.05}
    four_stopped = threading.Event()
    stopped = []

    def reply(request):
        assert four_stopped.wait(10)  # the calls that were let through stay open until then
        return Fake()(request)

    thrift = Thrift(parse_config(data), httpx.Client(transport=httpx.MockTransport(reply)))

    def one(i):
        try:
            return thrift.ask("t", user(str(i))).model
        except BudgetExceeded:
            stopped.append(i)
            if len(stopped) == 4:
                four_stopped.set()
            return "stopped"

    with ThreadPoolExecutor(6) as pool:
        got = list(pool.map(one, range(6)))
    assert sorted(got) == ["big", "big", "stopped", "stopped", "stopped", "stopped"]
    assert thrift.ledger.summary()["cost"] <= 0.05


def test_a_timeout_keeps_the_worst_price_and_a_refusal_costs_nothing(tmp_path):
    data = settings(tmp_path, steps=["big"])
    for answer, spent in ((429, False), (httpx.ReadTimeout("x"), True)):
        thrift = make(data, Fake(big=answer))
        with pytest.raises(NoAnswer):
            thrift.ask("t", user())
        assert (thrift.ledger.summary()["cost"] > 0) is spent


# Prices, trimming, checks


def test_cached_and_written_tokens_have_their_own_price():
    m = Model("m", "openai", "m", "", input=2, output=10, cached=0.1, cache_write=2.5)
    assert m.cost(Usage(input=1000, output=100, cached=600, cache_write=300)) == pytest.approx(
        (100 * 2 + 600 * 0.1 + 300 * 2.5 + 100 * 10) / 1e6
    )


def test_trimming_keeps_the_content():
    para = "word " * 60
    code = "def f():\n    return 1"
    messages = [
        {"role": "system", "content": f"{code}   \n\n\n\nend"},
        {"role": "user", "content": json.dumps({"a": [1, 2]}, indent=4)},
        {"role": "user", "content": f"{para}\n\nnew"},
        {"role": "user", "content": f"{para}\n\nnewer"},
    ]
    out = [m["content"] for m in trim(messages, ("whitespace", "json", "repeats"))]
    assert out[0] == f"{code}\n\nend"
    assert out[1] == '{"a":[1,2]}'
    assert out[2].startswith("word word") and out[3] == "[same paragraph as above]\n\nnewer"
    assert messages[1]["content"].count("\n") > 1  # the caller's list is untouched


def test_old_turns_are_dropped_but_not_the_instructions():
    messages = [{"role": "system", "content": "s"}]
    for i in range(4):
        messages += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]
    messages.append({"role": "user", "content": "q4"})
    assert [m["content"] for m in trim(messages, (), keep_turns=2)] == ["s", "q3", "a3", "q4"]


def test_trimmed_tokens_count_as_saved(tmp_path):
    text = json.dumps({"rows": [{"a": i} for i in range(50)]}, indent=8)
    r = make(settings(tmp_path, trim=["json"]), Fake()).ask("t", user(text))
    before, after = size(user(text)), size(trim(user(text), ("json",)))
    assert after < before / 2
    assert r.baseline == pytest.approx((round(100 * before / after) * 10 + 10 * 20) / 1e6)


@pytest.mark.parametrize(
    "check, answer, problem",
    [
        ({"type": "filled", "fields": ["a"]}, '{"a": [" "]}', "blank: a"),
        ({"type": "filled", "fields": ["a"]}, '{"a": 0}', None),
        ({"type": "quoted", "fields": ["a"]}, '{"a": ["40  Adults"]}', None),
        ({"type": "quoted", "fields": ["a"]}, '{"a": ["0 adults"]}', "not in the source: a"),
        ({"type": "mentioned", "field": "c", "words": ["placebo"]}, '{"c": []}', "probably missed: c"),
        ({"type": "mentioned", "field": "c", "words": ["sham"]}, '{"c": []}', None),
        ({"type": "min_chars", "chars": 5}, "abc", "shorter than 5 characters"),
        ({"type": "json"}, "[1]", "not a JSON object"),
    ],
)
def test_checks(check, answer, problem):
    assert run_checks((check,), answer, ABSTRACT) == ([problem] if problem else [])


# Configuration, server, command line


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("baseline",), "nope", "baseline"),
        (("routes", "t", "steps"), ["nope"], "no model named"),
        (("routes", "t", "trim"), ["nope"], "no trimmer"),
        (("routes", "t", "checks"), [{"type": "nope"}], "no check"),
        (("routes", "t", "typo"), 1, "typo"),
        (("models", "big", "provider"), "nope", "provider"),
        (("budget",), {"usd_per_dya": 1}, "usd_per_dya"),
    ],
)
def test_mistakes_in_the_configuration_are_named(tmp_path, path, value, message):
    data = settings(tmp_path)
    place = data
    for p in path[:-1]:
        place = place[p]
    place[path[-1]] = value
    with pytest.raises(ConfigError, match=message):
        parse_config(data)


def test_the_examples_are_valid():
    folder = Path(__file__).parents[1] / "examples"
    assert load_config(folder / "thrift.toml").routes["extract"].steps == ("pico-local", "luna")
    groq = load_config(folder / "thrift-groq.toml")
    assert {m.key_env for m in groq.models.values()} == {"", "GROQ_API_KEY"}


def test_env_file_does_not_replace_a_set_value(tmp_path, monkeypatch):
    monkeypatch.setenv("OLD", "kept")
    monkeypatch.setenv("NEW", "")
    monkeypatch.delenv("NEW")
    (tmp_path / ".env").write_text("OLD=x\nNEW='y'\n# C=1\nEMPTY=\n", encoding="utf-8")
    load_env(tmp_path / ".env")
    assert (os.environ["OLD"], os.environ["NEW"], "EMPTY" in os.environ) == ("kept", "y", False)


@pytest.fixture
def address(tmp_path):
    server = make_server(make(settings(tmp_path), Fake(small=500, local=[GOOD, "bad"])), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_the_server_speaks_the_openai_format(address):
    with httpx.Client(base_url=address, trust_env=False) as c:
        r = c.post("/v1/chat/completions", json={"model": "t", "messages": user()})
        assert r.json()["choices"][0]["message"]["content"] == GOOD
        assert (r.json()["model"], r.headers["x-thrift-passed"]) == ("local", "true")
        assert c.get("/v1/models").json()["data"][0]["id"] == "t"
        assert c.get("/report").json()["tasks"][0]["requests"] == 1


def test_the_server_refuses_what_it_should(address):
    body = {"model": "t", "messages": user()}
    with httpx.Client(base_url=address, trust_env=False) as c:

        def status(**kw):
            return c.post("/v1/chat/completions", **kw).status_code

        assert status(json=body, headers={"Origin": "https://example.com"}) == 403
        assert status(json=body, headers={"Host": "example.com"}) == 403
        assert status(content=json.dumps(body), headers={"Content-Type": "text/plain"}) == 415
        assert status(json=body | {"stream": True}) == 400
        assert status(json=body | {"model": "nope"}) == 404
        assert status(json={"model": "t"}) == 400


def test_reports_show_the_numbers_and_escape_names(tmp_path):
    data = settings(tmp_path)
    data["routes"]["<b>"] = data["routes"].pop("t")
    thrift = make(data, Fake(local="bad"))
    thrift.ask("<b>", user())
    s = thrift.ledger.summary()
    assert "Saved: 90%" in as_text(s)
    assert "&lt;b&gt;" in as_html(s) and "<b>" not in as_html(s)


def test_command_line(tmp_path, capsys, monkeypatch):
    text = (Path(__file__).parents[1] / "examples" / "thrift.toml").read_text(encoding="utf-8")
    path = tmp_path / "thrift.toml"
    path.write_text(text, encoding="utf-8")
    assert main(["--config", str(path), "check"]) == 0
    assert "extract: pico-local then luna" in capsys.readouterr().out
    assert main(["--config", str(path), "report"]) == 0
    monkeypatch.delenv("FROM_FILE", raising=False)
    (tmp_path / "keys").write_text("FROM_FILE=1", encoding="utf-8")
    assert main(["--config", str(path), "--env", str(tmp_path / "keys"), "check"]) == 0
    assert os.environ.pop("FROM_FILE") == "1"
    assert main(["--config", str(tmp_path / "none.toml"), "check"]) == 2
