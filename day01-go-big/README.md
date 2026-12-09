# Go Big with TabPFN-4: HIGGS, 100k to 10M rows in one context

Advent of TabPFN-4, door 1 ("Go Big"), track 3: **get the most out of it**. How does accuracy
and runtime change as TabPFN-4 sees more of a dataset, from 100k rows up to its 10M-row limit?

**Answer on HIGGS: it keeps improving all the way to 10M.** Each extra row of context bought
accuracy, with no sign of a plateau. With 10M rows TabPFN-4 reaches **ROC AUC 0.871** in 7.8
minutes, with no tuning, no features and one estimator (0.874 with the API default of 4 estimators). LightGBM trained on the same 10M rows
reaches 0.855, which is what TabPFN-4 already gets from 1M.

![AUC and wall time vs training rows](scale_curve.png)

**Video:** [video/go_big.mp4](video/go_big.mp4), 70 seconds, silent and captioned. It is generated from `results/` by `code/make_video.py`.

## Setup

- **Data:** [HIGGS](https://archive.ics.uci.edu/dataset/280/higgs) (UCI, 11M rows, 28 physics
  features, binary signal vs background). It is big, public and well studied, and known to
  reward more data.
- **Training sets:** the first N rows of the file, N = 100k, 300k, 1M, 3M, 10M. Each larger set
  contains the smaller ones.
- **Evaluation:** one fixed set of 50,000 rows (every 10th row of the standard 500k test tail),
  shared by every run. LightGBM early-stops on rows 10.0M to 10.1M, which no model trains on.
- **TabPFN:** `tabpfn-client` against the Prior Labs API, `n_estimators=1`, everything else
  default. TabPFN-4 is `v4_default`. TabPFN-3.5 (`v3.5_default`) is limited to 1.1M rows.
- **LightGBM 4.x:** lr 0.1, 255 leaves, min 100 per leaf, 0.8 feature and bagging fraction, up to
  5,000 rounds with early stopping after 100, on 4 vCPUs and 15 GB RAM.
- **Run on:** 2026-12-07. Credits are what the API quoted and charged, which were the same
  amounts. TabPFN timings are the client's wall clock, so they include the upload and the API's
  server time (hardware not disclosed). LightGBM ran locally.

## Results

| Model | Train rows | ROC AUC | Accuracy | Wall time | Credits |
|---|---:|---:|---:|---:|---:|
| TabPFN-4 | 100k | 0.8411 | 0.7557 | 8 s | 13,650 |
| TabPFN-4 | 300k | 0.8477 | 0.7626 | 14 s | 64,064 |
| TabPFN-4 | 1M | 0.8547 | 0.7696 | 23 s | 546,690 |
| TabPFN-4 | 3M | 0.8603 | 0.7740 | 71 s | 546,690 |
| TabPFN-4 | **10M** | **0.8710** | **0.7836** | 467 s | 546,690 |
| TabPFN-4, 4 estimators (API default) | 1M | 0.8562 | 0.7696 | 59 s | 2,186,759 |
| TabPFN-4, 4 estimators (API default) | **10M** | **0.8742** | **0.7860** | 1,709 s | 2,186,759 |
| TabPFN-3.5 | 100k | 0.8333 | 0.7499 | 10 s | 10,000 |
| TabPFN-3.5 | 1M | 0.8493 | 0.7632 | 219 s | 273,345 |
| LightGBM | 100k | 0.8106 | 0.7294 | 4 s | local |
| LightGBM | 300k | 0.8224 | 0.7405 | 7 s | local |
| LightGBM | 1M | 0.8335 | 0.7485 | 36 s | local |
| LightGBM | 3M | 0.8435 | 0.7588 | 196 s | local |
| LightGBM | 10M | 0.8554 | 0.7695 | 1,497 s | local |

Paired bootstrap on the 50k eval rows (200 resamples), TabPFN-4 at 10M minus TabPFN-4 at a smaller size:

| vs | AUC gain | 95% interval |
|---|---:|---:|
| 100k | +0.0299 | 0.0283 to 0.0315 |
| 1M | +0.0162 | 0.0149 to 0.0175 |
| 3M | +0.0107 | 0.0095 to 0.0117 |

## What the extra rows buy

1. **More context keeps paying on HIGGS.** AUC rises about 0.007 to 0.011 for each step of
   roughly 3x, and the 3M to 10M step is the largest. At 10M the curve is still climbing.
2. **The 10x over TabPFN-3.5 shows up twice.** At the same 1M rows, TabPFN-4 beats 3.5
   (0.855 vs 0.849) and was about 10x faster here (23 s vs 219 s). Above 1.1M rows, 3.5 can't
   take the data at all, and TabPFN-4 adds another +0.016.
3. **Above 1M rows, credits are flat.** The quote is 546,690 credits for 1M, 3M and 10M rows with
   a 50k test set, so for 50k predictions, 10M rows of context cost the same as 1M.
   Time is not flat: 10M rows took 7.8 minutes, most of it server-side prediction (421 s).
4. **TabPFN-4 at 1M matches LightGBM at 10M** (0.8547 vs 0.8554), in 23 s against 25 minutes on
   this laptop-class box.

## Honest caveats

- One dataset. On Kaggle Playground S6E12 (700k synthetic rows, see [day 3](../day03-impress-the-grandmaster/)),
  TabPFN-4 was flat from 90k to 350k rows on the same validation rows. HIGGS rewards scale;
  that synthetic set did not. Check your own data before paying for 10M rows.
- LightGBM is lightly tuned, and at 10M it stopped at 4,984 of 5,000 rounds, so it had not
  converged. A tuned GBM, or more rounds at a lower learning rate, would close some of the gap.
  The deep nets in Baldi et al. (2014) report about 0.885 AUC on HIGGS, so TabPFN-4 at 0.871
  is strong for zero tuning but is not the state of the art.
- The curve uses `n_estimators=1` to save credits. The API default of 4 (run on 2026-12-09 at 1M and
  10M rows) adds +0.0015 and +0.0032 AUC, for 4x the credits and 3.7x the time at 10M rows (28 minutes).
  A few more estimators help a little; 10x more rows helps far more.
- Wall times compare a hosted GPU service with a 4-vCPU container. They are not like-for-like
  hardware, but they are what each option costs a user in time.

## Reproduce

```bash
pip install -r ../requirements.txt
mkdir -p data && curl -L https://archive.ics.uci.edu/static/public/280/higgs.zip -o data/higgs.zip
unzip -d data data/higgs.zip
python -c "import pandas as pd, numpy as np; np.save('data/higgs.npy', pd.read_csv('data/HIGGS.csv.gz', header=None, dtype=np.float32).to_numpy())"
export TABPFN_TOKEN=...   # platform.priorlabs.ai, API keys
for n in 100000 300000 1000000 3000000 10000000; do python code/tp_run.py $n v4 1; python code/lgb_run.py $n; done
for n in 100000 1000000; do python code/tp_run.py $n v3.5 1; done
python code/plot.py        # results/*.json -> scale_curve.png and the table
python code/bootstrap.py   # the paired bootstrap table
```

Run these from this directory. `HIGGS_NPY` overrides the data path. A full rerun costs about 2.0M
TabPFN credits, and most of the time goes to LightGBM at 10M rows (25 minutes on 4 vCPUs).
