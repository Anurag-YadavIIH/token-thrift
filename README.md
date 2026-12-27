# token-thrift

Send each LLM task to the cheapest model that can do it, check the answer, and only pay for a stronger model when the
check fails. Every token and cent is written to a local ledger, with a hard spending limit.

In a cost replay of my [Medical Research Agent](https://github.com/Anurag-YadavIIH/medical-research-agent), 100 reports
cost **$1.30 instead of $4.81 (73% less)**, with the text people read still written by the strongest model of the setup. The
token counts are estimated from one real run and the prices are the providers' list prices. It is a price
calculation, not a quality test. [All numbers and limits](docs/results.md)

## How it works

```mermaid
flowchart LR
    A[Your app] --> T[Trim the prompt] --> C{Answered before?}
    C -- yes --> R[Answer, $0]
    C -- no --> B{Within budget?}
    B -- yes --> M[Cheapest model on the route] --> Q{Passes the checks?}
    Q -- yes --> R2[Answer]
    Q -- no --> N[Next model on the route] --> B
    B -- no --> S[Not sent]
```

| Part | What it does |
| --- | --- |
| **Routes** | One list of models per kind of task, cheapest first. OpenAI, Groq, any OpenAI-style API, and local models in Ollama. |
| **Checks** | Plain rules, no second model: valid JSON, no blank fields, quotes that really are in the source, facts that were probably missed, answers that were cut off. |
| **Trimming** | Compacts JSON, removes blank space and long repeated paragraphs. Dropping old chat turns is possible, but only if a route asks for it. |
| **Answer cache** | The same request is paid for once. Answers that fail a check are never kept. |
| **Budget** | The worst possible price is reserved before each call, so parallel calls cannot go over the limit together. |
| **Ledger** | Cost, tokens and savings per task and per model. Prompts are never stored. |

## Use it

```bash
pip install -e .
cp examples/thrift.toml thrift.toml     # models, prices, routes and budget
cp .env.example .env                    # your keys; Git ignores this file
thrift check                            # shows the routes, calls no model
```

**In Python**

```python
from token_thrift import Thrift, load_config

thrift = Thrift(load_config("thrift.toml"))
r = thrift.ask(
    "small", [{"role": "user", "content": "Reply in JSON: PubMed search terms for vitamin D and falls"}]
)
print(r.text, r.model, r.cost, r.ok)  # r.ok is False if no model passed the checks
```

In Python the keys come from the environment. `token_thrift.config.load_env()` reads a `.env` file.

**In an app you already have**, without changing its prompts: run `thrift serve`, set the app's OpenAI base URL to
`http://127.0.0.1:8484/v1`, and use a route name such as `small` as the model name.

**See what it saved:** `thrift report`, or `thrift report --html report.html`.

## What I learned

**The free model is not always the cheapest choice.** My fine-tuned local model costs nothing per call, but it does not
write a summary of the findings. In the agent, the later steps then have to read the whole abstracts, and 100 reports cost
$1.53 instead of $1.30. For pulling facts out of a large collection it is the other way round: about $0.33 for 10,000
abstracts, against $1.64 with the cheapest hosted model.

**Simple rules find weak answers.** On 464 validation abstracts, the checks keep 80% of the local model's answers and pass
on the rest. That 20% contains 25 of its 40 missed control groups.

## Limits

- It has been tested with simulated providers. It has not run against a paid API yet.
- The savings are prices only. Whether the cheaper model is good enough for a task has to be measured for that task.
- No streaming, because an answer is checked before it is returned.
- Savings are compared with an estimate, explained under each report. Prices in the example change, so check them.

## Development

```bash
pip install -e ".[dev]"
ruff check . && pytest
python benchmarks/replay.py             # the cost table, calls no model
```

MIT license.
