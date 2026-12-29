# token-thrift

A small Python tool that cuts the cost of apps built on large language models (LLMs). It sends each task to the cheapest model that can do it, checks the answer, and pays for a stronger model only when a check fails.

## At a glance

- **What:** a Python library and a local server that speaks the OpenAI format, so an existing app can use it without changing its prompts.
- **Problem:** many apps send every request to one expensive model, although most of their steps are simple.
- **Result:** on real reports of my [Medical Research Agent](https://github.com/Anurag-YadavIIH/medical-research-agent), the cost fell from 5.7 to **1.0 US cents per report, 82% less**. Five questions showed no clear loss of quality, but that is a small test.
- **How:** routes with cheap models first, rule-based checks, prompt trimming, an answer cache, a hard budget and a ledger of every call.
- **Built with:** Python, httpx, SQLite, OpenAI API, Groq API, Ollama, pytest, Ruff, GitHub Actions.

![Bar charts of the live test. Cost per report: gpt-6.2-sol 5.7 cents, mix 1.0, gpt-6-luna 0.3, gpt-oss-120b on Groq 0.8. Unsupported statements: 0, 2, 3 and 29.](docs/figures/live_test.png)

*An unsupported statement is one that the studies behind the report do not back up. The Groq reports cover four questions, the others five. On the free plan they cost nothing; the chart shows the list price.*

## In plain words

AI models are paid by the token, a piece of a word. Strong models can cost twenty times more than small ones. A large task usually has many easy steps, such as finding search terms, and a few hard ones, such as writing the final text. This tool gives the easy steps to a cheap model and looks at each answer before it is used. If an answer is broken or incomplete, the next model on the list tries. At the end you can see what every task cost and what it saved.

## How it works

![Diagram of one request: trim the prompt, look in the cache, reserve budget, ask the cheapest model, check the answer. If a check fails, the next model on the route tries.](docs/figures/how_it_works.png)

| Part | What it does |
| --- | --- |
| **Routes** | One list of models for each kind of task, cheapest first. Works with OpenAI, Groq, other OpenAI-style APIs, and local models in Ollama. |
| **Checks** | Plain rules, no second model: valid JSON, no blank fields, quotes that really are in the source, facts that were probably missed, answers that were cut off. |
| **Trimming** | Compacts JSON and removes blank space and long repeated paragraphs. It drops old chat turns only if a route asks for it. |
| **Answer cache** | The same request is paid for once. Answers that fail a check are never kept. |
| **Budget** | The highest possible price is reserved before each call, so parallel calls cannot break the limit together. A call that could go over the limit is not sent. |
| **Ledger** | Cost, tokens and savings for each task and model. Prompts are never stored. |

If no model on the route passes, the answer is marked as failed, so the app can decide what to do with it.

### See what was spent

![The spending page of token-thrift. It shows 1.04 dollars spent, against about 4.81 dollars for the strong model alone, 78% saved, with one table by task and one by model.](docs/figures/spending_page.png)

*The page that `thrift report --html report.html` writes. The data here is a simulation of 100 reports, in which one question in five was asked before. No model was called.*

## What I found

### A cheap model can do most of the steps

| Setup, real reports | Cost per report | Compared with the first row | Unsupported statements | Main results missing |
| --- | --- | --- | --- | --- |
| gpt-6.2-sol for everything | $0.0573 | | 0 | 3 |
| **Mix: gpt-6-luna, final report by gpt-6.2-sol** | **$0.0101** | **82% less** | 2 | 2 |
| gpt-6-luna for everything | $0.0031 | 95% less | 3 | 5 |
| gpt-oss-120b on Groq, 4 questions only | $0.0075 | 87% less | 29 | 3 |

The three OpenAI setups are close, and five questions cannot rank them. It is therefore not shown that the mix is worth three times the price of gpt-6-luna alone. The Groq setup was the worst in all four questions it finished. Details: [docs/results.md](docs/results.md#0-real-reports).

### Simple rules find weak answers

![Bar charts of the checks on 464 abstracts. 372 answers were kept and 92 passed on. Missed control groups: 15 of 101 among the kept answers, 25 of 29 among those passed on.](docs/figures/checks.png)

My [fine-tuned local model](https://github.com/Anurag-YadavIIH/clinical-trial-llm-finetuning) reads trial abstracts for free, but it often misses the control group, the patients a treatment is compared with. The checks pass on 20% of its answers, and those contain 25 of its 40 missed control groups. The other fields are hardly better among the kept answers, so the checks are no general measure of quality. I wrote the control group rule with this weakness in mind and did not test it on other data.

### Free is not always cheapest

![Bar charts of estimated cost. For 100 full reports: 1.30 dollars with hosted models only, 1.53 with the free local model for extraction. For facts from 10,000 abstracts: 1.64 against 0.33 dollars.](docs/figures/local_model.png)

In the agent, the local model makes a report dearer. It does not summarise the findings, so later steps have to read the whole abstracts, some of them with the expensive model. For collecting facts from many abstracts it is the other way round. These are estimates, not bills: [how they were calculated](docs/results.md#1-the-estimate-made-before-the-live-test).

## Why you can trust the numbers

- **Plan first.** The setups, the questions and the way of judging were [written down before the paid test](docs/live_test.md). The Groq setup was added later, before any report was read.
- **Real costs.** The live test uses the token counts reported by the providers, hidden reasoning included, at list price.
- **Open calculation.** [benchmarks/replay.py](benchmarks/replay.py) repeats the estimates without calling a model.
- **Tests.** 50 automated tests run on Linux and Windows on every push. They use simulated providers.
- **Charts from data.** [scripts/make_figures.py](scripts/make_figures.py) draws the charts from [docs/results.json](docs/results.json).

## Quick start

You need Git and Python 3.11 or newer. These steps need no API key and cost nothing:

```bash
git clone https://github.com/Anurag-YadavIIH/token-thrift.git
cd token-thrift
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
python benchmarks/replay.py      # the cost estimates
```

To use it with your own keys:

```bash
cp examples/thrift.toml thrift.toml     # models, prices, routes and budget
cp .env.example .env                    # write your keys here; Git ignores this file
thrift check                            # shows the routes, calls no model
```

**In an app you already have:** run `thrift serve`, set the app's OpenAI base URL to `http://127.0.0.1:8484/v1`, and use a route name such as `small` as the model name.

**In Python:**

```python
from token_thrift import Thrift, load_config

thrift = Thrift(load_config("thrift.toml"))
r = thrift.ask(
    "small", [{"role": "user", "content": "Reply in JSON: PubMed search terms for vitamin D and falls"}]
)
print(r.text, r.model, r.cost, r.ok)  # r.ok is False if no model passed the checks
```

Here the keys come from the environment. `token_thrift.config.load_env()` reads a `.env` file.

**See what it saved:** `thrift report`, or `thrift report --html report.html`.

## Repository map

| Folder | What it holds |
| --- | --- |
| [src/token_thrift](src/token_thrift) | The tool: routes, checks, trimming, budget, ledger, server and command line |
| [examples](examples) | Two setups: the one for my agent, and one with only a Groq key |
| [benchmarks](benchmarks) | Cost estimates, the check on 464 abstracts, and the live test |
| [docs](docs) | The test plan, all results and the figures |
| [scripts](scripts) | Draws the charts |
| [tests](tests) | Automated tests |

## Status and limitations

The tool works and is connected to my Medical Research Agent on my own computer, with gpt-6-luna first and Groq as the backup.

- **Small live test.** Five questions and 19 usable reports, read by an AI model (Claude), not by a clinician.
- **A passed check is not proof.** The first report after the test passed every check and still [described one review wrongly](docs/results.md#0-real-reports). Important answers need a person to check them.
- **The backup has not been needed yet.** Switching to Groq when OpenAI fails is tested only with simulated providers.
- **The local model is not fully repeatable.** After Ollama changed its graphics mode, half of its answers differed from earlier ones.
- **No streaming,** because an answer is checked before it is returned.
- **Savings are estimates.** They compare with the price of the strong model for the same tokens. Prices in the examples are from 27 December 2026, so check them.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

## How this was built

Built by Anurag Yadav, with help from Claude Code, an AI coding assistant.

## Licence

The code is under the [MIT licence](LICENSE).

## Contact

Anurag Yadav, [GitHub](https://github.com/Anurag-YadavIIH)
