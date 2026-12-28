# Live test plan

Written on 27 December 2026, before any report was made with a paid model through this tool. Results are added below the
plan, and the plan is not edited after that.

**Question.** What do real reports of the Medical Research Agent cost with three setups, and are the cheaper ones worse?

| Setup | Search terms, extraction, appraisal, comparison | Final report |
| --- | --- | --- |
| `sol` | gpt-6.2-sol | gpt-6.2-sol |
| `mix` | gpt-6-luna | gpt-6.2-sol |
| `luna` | gpt-6-luna | gpt-6-luna |

**Same input.** Five questions, fixed in `benchmarks/live_agent.py`. Each question is searched in PubMed once, with at most five
studies, and all setups get the same studies. Low reasoning effort everywhere. The answer cache is off.

**Limit.** $1.00 for the whole test, including `live_extract.py`, enforced by the budget of the tool. Setups are run question
by question. If the money runs out, only questions that all three setups finished are compared.

**Cost.** From the ledger: the tokens the provider reported, with hidden reasoning, at list price.

**Quality.** The reports are read without knowing which setup wrote them. For each report:

1. sections left blank, and citations that the agent removed because the study was not retrieved;
2. statements that the abstracts do not support;
3. main results of the studies that are missing;
4. for each question, which report is best and which is worst, or a tie.

The reader is Claude, an AI model, not a clinician. Five questions can show a large difference in quality, not a small one.

**Reading the result.** The mix is worth its price only if its reports are better than those of `luna`. If they are not, `luna` is the
recommendation, and this is reported as it is. A report is never repeated because it is weak, only after a technical fault, which is
written down here.

**Local model.** `benchmarks/live_extract.py` sends the first 20 validation abstracts through the `extract` route with the real
model in Ollama. Its answers must equal those saved earlier for the same abstracts. This checks the connection, not quality.

## Addition

Written on 27 December 2026 while the first runs were under way, before any report was read. A fourth setup, `groq`, uses
gpt-oss-120b on Groq for every step, on the free plan. It gets the same studies and is judged blind with the others. The question
is whether an OpenAI key is needed at all.

## Technical fault

Groq's free plan allows 100 requests a day. The limit ended the `groq` run during questions 4 and 5. Both were repeated on 28 December, as
the plan allows. Question 4 finished, and question 5 hit the limit again, so its `groq` report is not in the comparison.

The results are in [results.md](results.md).
