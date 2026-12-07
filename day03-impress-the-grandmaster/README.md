# Door 3: Impress the Grandmaster (Track A, Kaggle Playground S6E12)

Kaggle Playground Series S6E12: employee attrition, scored by ROC AUC. We used our own TabPFN
pipeline, not Autofit. The full experiment log, including the dead ends, is in [LOG.md](LOG.md).

Kaggle user: **vuln**. Competition: [playground-series-s6e12](https://www.kaggle.com/competitions/playground-series-s6e12).

![Public leaderboard by submission](leaderboard.png)

**Video:** [video/s6e12.mp4](video/s6e12.mp4), 45 seconds, silent and captioned (`code/make_figures.py`).

## Result

Best public leaderboard score: **0.83857**, rank 269 of 977 on 2026-12-07 (top 28%; #1 is 0.83945,
median 0.83757). It comes from a
nested logistic stack of LightGBM and XGBoost with per-value target encoding, a raw LightGBM, a
generative field-token transformer and RealMLP.

| Submission | Public LB |
|---|---|
| TabPFN-4, all 700k rows, defaults | 0.83747 |
| Rank blend TabPFN-4 + LGB + XGB + CatBoost | 0.83766 |
| Rank blend TabPFN-4 0.55 + LGB per-value TE 0.35 + Cat 0.10 | 0.83795 |
| Nested stack: LGB-TE, XGB-TE, LGB raw, gentf2, RealMLP (CV 0.83734) | **0.83857** |

## What we told the pipeline about the data, and what changed

1. **Each distinct value has its own target rate.** The public notebooks and our own checks show
   that the generator gives every distinct value its own attrition rate. For example, burnout
   4.9 and 5.0 give 0.237 and 0.333. So we treated every value of every column as a category
   and added out-of-fold per-value target encoding.
   *Changed:* LightGBM CV 0.83534 -> 0.83605, and the blend's public LB 0.83766 -> 0.83795.
2. **The original 5,000-row dataset is available.** Kaggle says S6E12 was generated from it.
   *Changed:* almost nothing (+0.0001). At 700k synthetic rows it isn't a lever.
3. **The stack needs members that see the data differently.** The GBMs agree with each other, so
   we added a generative field-token transformer (class-conditional likelihood over value
   tokens) and RealMLP on value tokens.
   *Changed:* nested stack CV 0.83645 -> 0.83734, public LB 0.83857.

## What we learned about TabPFN-4 here

- **Out of the box it beats the GBMs.** TabPFN-4 with defaults matched a tuned LightGBM (0.8346
  vs 0.8319 CV) with no feature work.
- **More rows bought nothing.** On the same validation rows, TabPFN-4 was flat from about 90k
  to 350k training rows. An earlier "200k beats 100k" came from comparing different validation
  sets. Compare with [door 1](../day01-go-big/), where HIGGS keeps improving up to 10M rows.
- **Per-value target encoding helps the GBMs, not TabPFN.** The data generator gives each
  distinct value its own attrition rate. TabPFN already picks that up in context, so the
  encodings add nothing for it.
- **It doesn't help the final stack.** As a stack member it got a slightly negative weight
  (nested 0.83733 with it, 0.83734 without).

## Code

`code/` holds the scripts as they ran. They have not been cleaned up for rerunning elsewhere:
the paths point at our working environment, and the GPU members ran on Modal.

- `members.py`: CPU members (LGB/XGB with per-value TE, token GLM) on the community 5-fold split
- `gpu_members.py`: GPU members (generative field-token transformer, RealMLP, TabPFN-3.5 fine-tune)
- `stack.py`: the nested logistic stack
