# Results

Measured on 27 December 2026. No model was called for this page, so nothing here says how good an answer is, except in
the second section.

## 1. What 100 reports of the Medical Research Agent would cost

| Setup | 100 reports | Compared with the first row |
| --- | --- | --- |
| gpt-6.2-sol for everything | $4.81 | |
| **Mix: gpt-6-luna for the small steps, gpt-6.2-sol for the report** | **$1.30** | **73% less** |
| The same mix, when 1 in 5 questions was asked before | $1.04 | 78% less |
| The mix, with the local model for extraction | $1.53 | 68% less |
| gpt-oss-120b on Groq for everything, paid plan | $0.49 | 90% less |
| gpt-6-luna for everything | $0.24 | 95% less |

The last two rows are cheaper than the mix. The mix is only worth its price if gpt-6.2-sol writes better reports, and that
has not been measured.

**Why the free local model makes the agent dearer.** It returns the population, treatment, control, outcomes and
size, but no main findings. The agent then puts the whole abstract into the comparison and report steps, and their input grows from
about 1,700 to 4,600 tokens. Part of that goes to the most expensive model.

**How it was calculated.** `benchmarks/replay.py` sends 100 reports with 4 studies each through the real router and
ledger, with a simulated network. The token counts come from one real run of the agent and are estimated at 4.4
characters per token. On five prompts with known counts, gpt-oss-120b had 4.4 to 4.6. Differences to a real bill:

- Hidden reasoning tokens are not included. They are charged as output, so real costs of the hosted models will be higher.
- One run with four studies is a small sample.
- Provider discounts for repeated prompt beginnings are not included. The prompts of this agent are mostly too short for them.

## 2. Do the checks find the weak answers of the local model?

The fine-tuned Qwen3-1.7B, 4-bit, on the 464 validation abstracts of
[clinical-trial-llm-finetuning](https://github.com/Anurag-YadavIIH/clinical-trial-llm-finetuning). The test set was not used.

| Answers | Abstracts | Mean field F1 | Control group missed |
| --- | --- | --- | --- |
| All | 464 | 0.608 | 40 of 130 |
| Kept by the checks | 372 (80%) | 0.621 | 15 of 101 |
| Passed on to the next model | 92 (20%) | 0.549 | 25 of 29 |

The checks are plain text rules. They find most of the missed control groups, but the other fields are hardly better among the
kept answers, so they are no general measure of quality. The rule for control groups was written with this known weakness of
the model in mind, and it was not tested on other data. How well the next model does on the 92 abstracts is not known yet.

## 3. What 10,000 abstracts would cost

Only the facts the local model was trained for, with its average of 625 input and 203 output tokens per abstract.

| Setup | 10,000 abstracts |
| --- | --- |
| gpt-6.2-sol | $32.80 |
| gpt-6-luna | $1.64 |
| Local model, then gpt-6-luna for the 20% that fail a check | $0.33 |

The local model needs about 5 seconds per abstract on a GTX 1050, so 10,000 take about 14 hours.

## Prices used

US dollars per million tokens, from [OpenAI](https://developers.openai.com/api/docs/pricing) and
[Groq](https://console.groq.com/docs/models).

| Model | Input | Output |
| --- | --- | --- |
| gpt-6.2-sol | 2.00 | 10.00 |
| gpt-6-luna | 0.10 | 0.50 |
| gpt-oss-120b on Groq | 0.33 | 0.71 |
