# Tinsel: a predictive agent that knows when to call TabPFN

Advent of TabPFN-4, door 10. Tinsel is an LLM agent for **one question about one table**. It decides
whether the question is a **lookup** (the answer is already in the rows) or a **prediction** (it
needs an estimate). Lookups go to SQL. Predictions go to TabPFN-4, and the answer comes back with
uncertainty, a holdout check against a naive baseline, and the features that mattered.

**Video:** [video/tinsel.mp4](video/tinsel.mp4), 68 seconds, silent and captioned, made from the
saved transcripts.

```
python -m tinsel.agent data/telco.csv "Which of our current customers are most likely to leave us?"
[route] prediction: Who will leave in the future isn't recorded; we must estimate Churn for customers whose Churn is blank.
[predict] {"target": "Churn", "where": "Churn IS NULL", "exclude": ["customerID"], "top": 10}
...10 customers with their churn probability, a holdout check (AUC 0.85, 81.5% vs 72.7% always-"stays"),
   and the top features: contract type, total charges, internet service.
Route: prediction - Who will leave isn't recorded, so I estimated churn for customers whose churn status is blank.
```

## Does it work?

**The predictions held up.** The 542 "current customers" in the churn table had their real outcome
hidden from Tinsel (`data/prepare.py`). After Tinsel answered, we scored its predictions against
those hidden labels (`eval_churn.py`):

| | |
|---|---|
| Current customers / actually left | 542 / 146 (26.9%) |
| ROC AUC of Tinsel's churn probabilities | **0.862** |
| Top 10 by predicted risk who actually left | **10 of 10** |
| Top 50 / top 100 | 40 / 70 |

**The routing works.** We wrote 24 questions over the two tables and labelled each one lookup,
prediction or ambiguous before running anything (`route_eval.py`). Only the routing step runs, so
this uses no TabPFN credits.

| | Claude Sonnet 5.5 |
|---|---|
| All 24 | 21 match |
| 20 clear-cut (lookup or prediction) | 19 match |

The one clear-cut miss was "How many bikes do we need at 6pm on a hot humid August weekday?".
Tinsel called it ambiguous ("need" could mean past evenings or a what-if) and still answered with an
estimate. Two questions we had labelled ambiguous ("Is tech support keeping customers?" and "Does
the weather matter for rentals?") went to lookup, with a stated reading. A second run scored 22/24
and 20/20, so expect a question or two to change from run to run.

## Five questions, end to end

Each one is saved in [`transcripts/`](transcripts/) with every tool call and result.

| Data | Question | Route | What Tinsel did |
|---|---|---|---|
| Telco churn | How many customers on month-to-month contracts have churned? | lookup | SQL: 1,529 of 3,588 with a known outcome (43%) |
| Telco churn | Which of our current customers are most likely to leave us? | prediction | TabPFN-4 on 6,501 known rows -> 542 probabilities. Top 10 all left (see above) |
| Bike rentals | Which hour of the day has the most rentals on average? | lookup | SQL: 5pm, about 461 an hour |
| Bike rentals | How many bikes at 8am on a rainy Monday in December 2012, 5°C, 90% humidity? | prediction | A what-if row -> median 377, 10-90% range 92 to 546. Says which inputs it filled in |
| Telco churn | Are our fiber optic customers leaving? | ambiguous | Picked "already left" (42% vs 19% for DSL), said so, and offered the prediction for the 248 open fiber customers |

## How it works

```
question + table
   │
   ▼
LLM (Claude Sonnet 5.5 via OpenRouter, any OpenAI-compatible endpoint works)
   │  1. route(kind = lookup | prediction | ambiguous, target_column, reason)   <- required first
   ├─ lookup ─────► sql(query)                 DuckDB over the table
   └─ prediction ─► predict(target, where | new_rows, exclude)
                       • rows to predict: a SQL condition (e.g. Churn IS NULL) or hypothetical rows
                       • trains on rows where the target is known; checks TabPFN-4's limits
                         (10M rows, 160 classes); picks classification or regression
                       • drops ID-like columns; quotes the TabPFN credits first, with a cap per call
                       • holdout check: 20% of known rows (up to 1,000) vs a naive baseline
                       • permutation importance in the same API call (shuffled copies stacked)
                       • classification -> class probabilities; regression -> 10/50/90% quantiles
                       • writes every prediction to predictions/*.csv
   ▼
plain-language answer: every number comes from a tool result, ending "Route: <kind> - <reason>"
```

- `tinsel/agent.py`: the loop, the system prompt and the three tools' schemas
- `tinsel/tools.py`: `describe`, `sql` and `predict` (TabPFN-4 through `tabpfn-client`)
- `route_eval.py`: the 24-question routing benchmark
- `eval_churn.py`: scores churn predictions against the hidden labels
- `make_video.py`: builds the video from `transcripts/`

The `predict` tool costs at most two fits and two predict calls. The five runs above used under
100k TabPFN credits in total.

## Run it

```bash
pip install -r ../requirements.txt
python data/prepare.py                      # downloads IBM's Telco churn sample and UCI/OpenML bike sharing
export TABPFN_TOKEN=...                     # platform.priorlabs.ai, API keys
export OPENROUTER_API_KEY=...               # or TINSEL_BASE_URL + TINSEL_API_KEY for another OpenAI-compatible API
python -m tinsel.agent data/telco.csv "Which of our current customers are most likely to leave us?" out.json
python eval_churn.py                         # score the latest churn predictions
python route_eval.py                         # routing benchmark (LLM only)
```

`TINSEL_MODEL` picks the model (default `anthropic/claude-sonnet-5.5`). `TINSEL_MAX_CREDITS` caps the
TabPFN credits for one `predict` call (default 600,000).

## Limits

- One table per question. Joins across tables are door 15's job (TabPFN-Rel).
- The routing benchmark is small (24 questions) and written by us.
- Hypothetical rows depend on the LLM filling in the columns the question leaves out. Tinsel says
  which values it assumed, but a bad assumption still gives a bad estimate.
- The holdout check is random, so it overstates accuracy on time-ordered data. For forecasts,
  use a time split (see [door 8](../day08-thinking/)).

Data: [IBM Telco customer churn sample](https://github.com/IBM/telco-customer-churn-on-icp4d) and
[Bike Sharing (UCI, via OpenML 42712)](https://www.openml.org/d/42712).
