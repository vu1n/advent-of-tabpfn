# TabPFN-4 Thinking: when is it worth switching on?

Advent of TabPFN-4, door 8. We ran TabPFN-4 with Thinking **off**, **micro** (5-minute fit
budget) and **mini** (15 minutes) on four datasets of different kinds. For each run we recorded
accuracy, server fit time, queue time, wall time and credits. On HIGGS we also compared Thinking
with the other way to spend the same credits: giving TabPFN-4 more rows
([door 1](../day01-go-big/)).

![Error cut per credit](pareto.png)

**Video:** [video/thinking.mp4](video/thinking.mp4), 50 seconds, silent and captioned.

## Marzipan's rule of thumb

1. **Turn Thinking on when the rows have structure you can name.** That means a time order
   (`time_col`) or groups (`group_col`). This was the only clear win we found. On hourly bike
   rentals with a time-ordered split, Thinking with `time_col` cut RMSE by 1.4% (95% CI 0.6 to
   2.1%). The same Thinking fit without `time_col` did nothing (-0.2%, CI -0.5 to +0.1%).
2. **If you can add rows, add rows first.** On HIGGS, Thinking micro cut the error by 0.7% for
   about 360k credits. Going from 100k to 300k rows without Thinking cut it by 3.6% for 64k
   credits, about 30x more improvement per credit.
3. **Start with `micro`.** On three of the four datasets the fit finished well inside micro's
   5-minute budget, and mini returned the same model. Only HIGGS used mini's longer budget,
   and it gained just +0.03 points. As the docs say, if the fit finishes early, more effort
   won't help.
4. **Small data: cheap to try, hard to prove.** On credit-g (700 training rows), the micro fit
   took 23 seconds and about 29k credits all in. The AUC gain (+0.004) is within noise on 300
   test rows (CI -3% to +7%).
5. **Plan for the queue, not the fit.** On door 8's opening night, fits of 23 s to 5 min waited
   4 to 53 minutes in the queue before they started. Use `submit_fit()` and collect the result
   later, and leave Thinking off for anything interactive.

## Setup

| Dataset | Task | Train / test | Split | Metric |
|---|---|---|---|---|
| [credit-g](https://www.openml.org/d/31) | classification, 20 features | 700 / 300 | stratified random, seed 0 | ROC AUC |
| [House sales](https://www.openml.org/d/42731) (King County) | regression on log price, 21 features | 17,290 / 4,323 | random, seed 0 | RMSE |
| [Bike sharing, hourly](https://www.openml.org/d/42712) | regression on rentals per hour, 12 features + hour index `t` | 13,903 / 3,476 | **time-ordered**: first 80% / last 20% | RMSE |
| [HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) | classification, 28 features | 100,000 / 50,000 | first 100k rows; same 50k eval rows as door 1 | ROC AUC |

`tabpfn-client` 0.11.4, `model_path="v4_default"`. Thinking runs use `thinking_metric` set to
the metric above (`roc_auc` or `rmse`). On bike sharing they also pass `time_col="t"`
(`time_col` works only with Thinking). Every run sees the same columns. Runs took place on
2026-12-08 between 00:10 and 02:00 UTC.

## Results

Error cut = relative reduction of (1 - AUC) or RMSE against Thinking off on the same test rows.
"Server fit" and "queue" are the server's own timings. Wall time is what the client waited.

| Dataset | Thinking | Score | Error cut | Server fit | Queue | Wall | Credits |
|---|---|---:|---:|---:|---:|---:|---:|
| credit-g | off | 0.8138 | | | | 0.0 min | 12,000 |
| credit-g | micro | 0.8176 | +1.9% | 23 s | 32 min | 32.9 min | 29,467 |
| credit-g | mini | 0.8180 | +2.2% | 23 s | 8 min | 8.3 min | 29,467 |
| house sales | off | 0.1413 | | | | 0.1 min | 12,000 |
| house sales | micro | 0.1413 | +0.0% | 220 s | 51 min | 55.3 min | 195,084 |
| house sales | mini | 0.1413 | +0.0% | 212 s | 5 min | 8.9 min | 188,402 |
| bike hourly | off | 60.24 | | | | 0.1 min | 12,000 |
| bike hourly | micro, no `time_col` | 60.35 | -0.2% | 160 s | 0 min | 3.4 min | 144,321 |
| bike hourly | micro | **59.42** | **+1.4%** | 166 s | 0 min | 3.4 min | 149,076 |
| bike hourly | mini | 59.42 | +1.4% | 171 s | 0 min | 3.4 min | 153,609 |
| HIGGS 100k | off | 0.8420 | | | | 0.4 min | 54,601 |
| HIGGS 100k | micro | 0.8431 | +0.7% | 307 s | 53 min | 58.9 min | 361,798 |
| HIGGS 100k | mini | 0.8432 | +0.8% | 908 s | 4 min | 22.8 min | 857,580 |
| HIGGS, 300k rows | off | 0.8477 | +3.6% | | | 0.2 min | 64,064 |
| HIGGS, 1M rows | off | 0.8547 | +8.1% | | | 0.4 min | 546,690 |

Paired bootstrap of the error cut (500 resamples of the test rows, `code/bootstrap.py`):

| Dataset | Thinking | Error cut | 95% interval |
|---|---|---:|---:|
| credit-g | micro / mini | +1.9% / +2.2% | -3.1 to +7.3% / -2.9 to +7.6% |
| house sales | micro / mini | +0.0% / +0.0% | -0.2 to +0.2% |
| bike hourly | micro, no `time_col` | -0.2% | -0.5 to +0.1% |
| bike hourly | micro / mini | +1.4% / +1.4% | +0.6 to +2.1% |
| HIGGS 100k | micro / mini | +0.7% / +0.8% | +0.5 to +1.0% |

### How Thinking is billed

The quote for a Thinking fit depends only on the effort level, not on the data size: micro
247,200, mini 741,600 and low 1,483,200 credits. The quote is a **reservation**. Our account was
charged the full quote when each fit was submitted, and the unused part came back when the fit
finished early. Over the day, "fit seconds x 824 credits/s (the micro quote / 300 s) + the
quoted predict" matched the account's usage within 2%. The credits column uses that estimate. (`credits_charged` in
`results/*.json` is the account's usage change over each run, so it overlaps for runs that were in flight together.)
So a Thinking fit on small data is cheap (credit-g: 23 s, about 19k credits for the fit). The
cost is time: in the queue and the fit budget.

## Caveats

- One split per dataset. Bootstrap intervals cover test-row noise, not split-to-split variance.
- `n_estimators` stays at the API default throughout.
- The queue times reflect one night, the opening night of this door. They will vary.
- On credit-g the mini run reported the same 23 s server fit as micro, so it may have reused
  that fit.

## Reproduce

```bash
pip install -r ../requirements.txt
export TABPFN_TOKEN=...      # platform.priorlabs.ai, API keys
export HIGGS_NPY=../day01-go-big/data/higgs.npy   # see door 1 for the download
for d in credit_g house_sales bike_hourly higgs100k; do for m in off micro mini; do python code/run.py $d $m; done; done
python code/run.py bike_hourly micro-notime
python code/analyze.py       # summary.json, pareto.png and the results table
python code/bootstrap.py     # the bootstrap table
python code/make_video.py    # video/thinking.mp4
```

A full rerun costs about 2.3M credits. The daily cap is 5M.
