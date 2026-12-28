# token-thrift

Send each LLM task to the cheapest model that can do it, check the answer, and only pay for a stronger model when the
check fails. Every token and cent is written to a local ledger, with a hard spending limit.

I tested it with real reports of my [Medical Research Agent](https://github.com/Anurag-YadavIIH/medical-research-agent). Using
a cheap model for the small steps and a strong one only for the final text cut the cost of a report from 5.7 cents to 1.0 cent,
**82% less**, and a blind reading of five questions found no clear loss of quality. The reader was an AI model, so
this is a first indication and no clinical review. [All numbers and limits](docs/results.md)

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
`http://127.0.0.1:8484/v1`, and use a route name such as `small` as the model name. My Medical Research Agent runs this way,
with gpt-6-luna first and Groq as the backup.

**See what it saved:** `thrift report`, or `thrift report --html report.html`.

## What I learned

**The free model is not always the cheapest choice.** My fine-tuned local model costs nothing per call, but it does not
write a summary of the findings. In the agent, the later steps then have to read the whole abstracts, and by my estimate 100 reports
cost $1.53 instead of $1.30. For pulling facts out of a large collection it is the other way round: about $0.33 for 10,000
abstracts, against $1.64 with the cheapest hosted model.

**Simple rules find weak answers.** On 464 validation abstracts, the checks keep 80% of the local model's answers and pass
on the rest. That 20% contains 25 of its 40 missed control groups.

**A free plan can be the expensive choice.** Reports made only with gpt-oss-120b on Groq's free plan had 29 unsupported statements in
four questions. The OpenAI setups had 0 to 1 in the same four. The free plan also ends after 100 requests a day, about 7 reports.

## Limits

- The live test is small: five questions, 19 usable reports, one reader, and that reader was an AI model.
- Even a report that passes every check can be wrong. The checks find blank, cut-off or unsupported fields, not every false
  statement.
- The local model is not fully repeatable. After Ollama changed its graphics mode, half of its answers differed from earlier ones.
- Whether the cheaper model is good enough for a task has to be measured for that task.
- No streaming, because an answer is checked before it is returned.
- Savings are compared with an estimate, explained under each report. Prices in the example change, so check them.

## Development

```bash
pip install -e ".[dev]"
ruff check . && pytest
python benchmarks/replay.py             # the cost table, calls no model
```

MIT license.
