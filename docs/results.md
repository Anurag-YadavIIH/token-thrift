# Results

Measured on 27 and 28 December 2026. Section 0 uses real reports. Sections 1 and 3 are price calculations and say nothing about how
good an answer is.

## 0. Real reports

Five questions, five studies each, the same studies for every setup. The plan was written first: [live_test.md](live_test.md). Costs
are the tokens reported by the provider at list price, with hidden reasoning. The OpenAI reports cost $0.35 in total.

| Setup | Cost per report | Compared with `sol` | Unsupported statements | Main results missing | Errors in extracted data |
| --- | --- | --- | --- | --- | --- |
| `sol`: gpt-6.2-sol for everything | $0.0573 | | 0 | 3 | 3 |
| **`mix`: gpt-6-luna, final report by gpt-6.2-sol** | **$0.0101** | **82% less** | 2 | 2 | 2 |
| `luna`: gpt-6-luna for everything | $0.0031 | 95% less | 3 | 5 | 0 |
| `groq`: gpt-oss-120b for everything, 4 questions only | $0.0075, free on the free plan | 87% less | 29 | 3 | 9 |

| Question | Best | Worst |
| --- | --- | --- |
| Metformin and cardiovascular events | `sol` | `groq` |
| Cognitive behavioural therapy for insomnia | `mix` | `groq` |
| Probiotics and diarrhoea in children | `sol` | `groq` |
| Cross-linking for keratoconus | `luna` | `groq` |
| Physiotherapy after knee replacement, without `groq` | `mix` | `luna` |

**What this shows.** The three OpenAI setups are close, and five questions cannot rank them. The edge of `mix` over `luna` is small, so
it is not shown that `mix` is worth three times the price of `luna`. `groq` was worst in all four questions it finished, by a wide margin.

**Limits.** The reader was an AI model (Claude), not a clinician. The style of the `groq` reports was recognisable, so the reading was
not fully blind. For the first two questions the studies found hardly address the question. The fifth `groq` report is
missing because the free plan allows 100 requests a day and one report needs 13. No report was repeated for its quality.

**A later report shows what this test can miss.** The first report made with the agent connected to this tool (vitamin C and
colds, only gpt-6-luna, $0.0034) said that a review found no benefit from vitamin C. That review was about other vitamins and zinc. A cheap
report still has to be checked against its sources.

**Local model.** Of the first 20 validation abstracts, 16 stayed with the local model and 4 went on to gpt-oss-120b, where only 1 of the
4 answers passed the checks. The plan asked for the same local answers as before, and that failed: 8 of 16 were the same. Ollama had switched
to another graphics mode (Vulkan). In the earlier mode (CUDA), 19 of 20 were the same.

## 1. The estimate made before the live test

Kept for comparison. The real saving of the mix was 82%, and it was estimated at 73%.

| Setup | 100 reports | Compared with the first row |
| --- | --- | --- |
| gpt-6.2-sol for everything | $4.81 | |
| **Mix: gpt-6-luna for the small steps, gpt-6.2-sol for the report** | **$1.30** | **73% less** |
| The same mix, when 1 in 5 questions was asked before | $1.04 | 78% less |
| The mix, with the local model for extraction | $1.53 | 68% less |
| gpt-oss-120b on Groq for everything, paid plan | $0.49 | 90% less |
| gpt-6-luna for everything | $0.24 | 95% less |

The last two rows are cheaper than the mix. The mix is only worth its price if gpt-6.2-sol writes better reports. Five questions
(section 0) were too few to show that.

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
the model in mind, and it was not tested on other data.

**With gpt-6-luna as the next model.** Its saved answers for the same abstracts were put in place of the 92 that failed.

| 464 validation abstracts | Local model alone | gpt-6-luna alone | Local, then gpt-6-luna |
| --- | --- | --- | --- |
| Paid calls | 0 | 464 | 92 |
| Mean field F1 | 0.608 | 0.562 | **0.612** |
| Control group missed | 40 of 130 | 12 of 130 | 19 of 130 |
| Control group named where there is none | 60 of 334 | 118 of 334 | 90 of 334 |
| Sample size correct | 96.6% | 84.0% | 92.4% |

- Against gpt-6-luna alone the route scores higher (+0.050, 95% interval 0.033 to 0.066) with 80% fewer paid calls.
- Against the local model alone there is no clear gain (+0.004, interval -0.018 to 0.029). It misses half as many control groups,
  but names more that are not there and gets fewer sample sizes right.
- gpt-6-luna was given three examples in its prompt, and the local model none. In the route it would get the prompt without
  examples, so it may do worse than here.

## 3. What 10,000 abstracts would cost

Only the facts the local model was trained for, with its average of 625 input and 203 output tokens per abstract.

| Setup | 10,000 abstracts |
| --- | --- |
| gpt-6.2-sol | $32.80 |
| gpt-6-luna | $1.64 |
| Local model, then gpt-6-luna for the 20% that fail a check | $0.33 |

gpt-6-luna also charges for hidden reasoning. In the comparison above that was 218 tokens per abstract on average, which adds
about $1.09 per 10,000 paid calls.

The local model needs about 5 seconds per abstract on a GTX 1050, so 10,000 take about 14 hours.

## Prices used

US dollars per million tokens, from [OpenAI](https://developers.openai.com/api/docs/pricing) and
[Groq](https://console.groq.com/docs/models).

| Model | Input | Output |
| --- | --- | --- |
| gpt-6.2-sol | 2.00 | 10.00 |
| gpt-6-luna | 0.10 | 0.50 |
| gpt-oss-120b on Groq | 0.33 | 0.71 |
