# Door 3: Impress the Grandmaster (Track A, Kaggle Playground S6E12)

Kaggle Playground Series S6E12: employee attrition, scored by ROC AUC. We used our own TabPFN
pipeline, not Autofit. The full experiment log, including the dead ends, is in [LOG.md](LOG.md).

## Result

Best public leaderboard score: **0.83857** (about 230th of 850 on 2026-12-06). It comes from a
nested logistic stack of LightGBM and XGBoost with per-value target encoding, a raw LightGBM, a
generative field-token transformer and RealMLP.

| Submission | Public LB |
|---|---|
| TabPFN-4, all 700k rows, defaults | 0.83747 |
| Rank blend TabPFN-4 + LGB + XGB + CatBoost | 0.83766 |
| Rank blend TabPFN-4 0.55 + LGB per-value TE 0.35 + Cat 0.10 | 0.83795 |
| Nested stack: LGB-TE, XGB-TE, LGB raw, gentf2, RealMLP (CV 0.83734) | **0.83857** |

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
