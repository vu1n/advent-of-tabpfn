# Advent Door 3: Playground S6E12 (employee attrition, ROC AUC) with wade

Model: TabPFN-4 via tabpfn-client (pricing `tabpfn_v4_2026_11`, n_estimators 4 by default). 8-fold CV, folds = hash(id) % 8.

| Run | Train rows | CV AUC |
|---|---|---|
| baseline (class share) | 100k | 0.4924 |
| LightGBM (ref, 5-fold, outside wade) | 100k | 0.8319 |
| LightGBM (ref, 5-fold, outside wade) | 700k | 0.8352 |
| TabPFN-4 default | 100k | 0.8346 |
| TabPFN-4 n_estimators=8 | 100k | 0.8347 |
| TabPFN-4 + 7 ratio/interaction features | 100k | 0.8344 |
| TabPFN-4 default | 200k | 0.8365 |

Final: TabPFN-4 fit on all 699,689 train rows, predicting 299,867 test rows (~2M tokens, 2 min).
Submission file: s6e12-submission-tabpfn4-full.csv (not yet submitted).

Public LB on 2026-12-05: top 0.83945, 10th 0.83891, median 0.8376 (769 teams).

## Submissions

| When (UTC) | Model | Public LB | Rank on 2026-12-05 board |
|---|---|---|---|
| 2026-12-06 00:50 | TabPFN-4 default, all 700k rows | 0.83747 | ~409 of 769 (median 0.8376) |
| 2026-12-06 05:21 | Rank blend TabPFN-4 + LGB + XGB + Cat | 0.83766 | best so far; board now ~813 teams, median 0.83759 |
| 2026-12-06 06:11 | Rank blend TabPFN-4 0.55 + LGB per-value TE 0.35 + Cat 0.10 | 0.83795 | best so far |
| 2026-12-06 11:17 | Nested stack: LGB-TE, XGB-TE, LGB raw, gentf2, RealMLP (CV 0.83734) | 0.83857 | ~230 of 850 |

## Round 2: GBMs on the same 200k folds, rank blend (no TabPFN quota)

| Model | 200k OOF AUC |
|---|---|
| TabPFN-4 | 0.83653 |
| LightGBM | 0.83534 |
| XGBoost | 0.83535 |
| CatBoost | 0.83495 |
| Rank blend 0.65 TabPFN / 0.15 LGB / 0.10 XGB / 0.10 Cat | 0.83676 |

Blend submission: s6e12-submission-blend.csv (test predictions from full-700k fits of each model).

## Original dataset

Kaggle says S6E12 was generated from "Employee Attrition & HR Analytics 2026" (uditjain13/employee-attrition-and-hr-analytics-2026, CC0, 5,000 rows, same 28 columns, attrition rate 17.9%).
Adding its rows as train-only rows to LightGBM on the 200k folds: 0.83534 -> 0.83546 (+0.0001). Not a big lever at 700k synthetic rows.

## What the public notebooks do (read 2026-12-06)

- The top public LB (~0.8389) comes from stacking public OOF "banks": 200-265 models from about 20 authors, a nested logistic stack, then fixed rank blends with other public submissions. Their own-model-only stacks sit around nested CV 0.8371-0.8372 and LB ~0.8386.
- Main data finding (goodpjw2008, megayak): the generator gives each distinct value its own attrition rate (a "staircase": burnout 4.9 -> 5.0 moves attrition 0.237 -> 0.333). So people use per-value target encoding (every value as a token), decimal digits, and shallow trees or GLMs on those encodings.
- Public LB runs about +0.0015 above CV for these files.

## Round 3: per-value target encoding (no TabPFN quota)

LightGBM plus out-of-fold per-value target encoding of all 28 columns, on the 200k folds: 0.83534 -> 0.83605.
Rank blend of 0.6 TabPFN-4 with 0.4 LGB+TE: 0.83691 (was 0.83676).

## Round 4 (2026-12-06, ~0.5M tokens): what TabPFN-4 gains from features and rows

All on one fixed validation set (wade cv fold 0, 12,595 rows), so the numbers compare like for like.

| Run | Fold 0 AUC |
|---|---|
| TabPFN-4 raw, 87k training rows | 0.8285 |
| TabPFN-4 raw, 175k | 0.8280 |
| TabPFN-4 raw, 350k | 0.8283 |
| TabPFN-4 raw, 4 bags of 87k averaged | 0.8287 |
| TabPFN-4 raw + per-value TE (folds 0/1 vs raw: 0.8275/0.8357 vs 0.8277/0.8352) | about +0.0002 |
| TabPFN-4 on TE only | about -0.0010 |

**Correction:** the earlier "200k beats 100k" (0.8365 vs 0.8346) compared different validation rows (cv200 vs cv). On the same rows, TabPFN-4 is flat from ~90k to 350k training rows here. So the 2M-token full-data fit buys nothing over a ~0.3M fit on 100k rows, and per-value encodings don't help TabPFN (it already picks the per-value effects up in context); they help the GBMs.

## Round 5: own stack on the community split (StratifiedKFold(5, shuffle, 42), all 700k rows)

| Member | OOF AUC |
|---|---|
| LightGBM raw + per-value TE | 0.83630 |
| XGBoost raw + per-value TE | 0.83633 |
| LightGBM raw | 0.83601 |
| Logistic regression on value tokens | 0.83492 |
| LightGBM started from the token GLM's logit | 0.83547 |
| Bernoulli naive Bayes on tokens | 0.82212 |

Nested logistic stack (scored on a second split, seed 7): GBMs only 0.83645; + token GLM 0.83662; + GLM-boosted LightGBM 0.83662.
Feature ablations (LightGBM + TE, folds 0/1, base 0.83623): digits 0.83625, value frequency 0.83624, original-data teacher score 0.83624, 10 non-additive pairs 0.83631.
Code: advent/stack/{members,ablate,stack,tp_member}.py in the wade working tree.

## GPU members on Modal (2026-12-06), community 5-fold split, in s6e12-members/
| Member | CV AUC |
|---|---|
| gentf2 (public target-first generative transformer, 3 seeds x 30 epochs) | 0.83700 |
| realmlp_tok (CPU, other thread) | 0.83676 |
| tabpfn35_base (TabPFN 3.5 open weights, 50k context) | 0.83268 |
TabPFN 3.5 fine-tuning did not help on fold 0 (+0.0002 at lr 1e-5, -0.0009 at lr 5e-5), so it was not run on 5 folds.
Rank blend gentf2 0.5 + realmlp_tok 0.5: 0.83730.

## Round 6: GPU members from the Modal thread

gentf2 (generative field-token transformer, 3 seeds) 0.83700, realmlp_tok 0.83676, tabpfn35_base (TabPFN 3.5 open weights, 50k context) 0.83268; the 3.5 fine-tune did not help on fold 0.
Nested stack of lgb_te, xgb_te, lgb_raw, gentf2, realmlp_tok: **0.83734** (weights 0.10 / 0.11 / 0.08 / 0.86 / 0.45). Adding glm_tok, glmboost, tabpfn35: 0.83733.
Candidate: s6e12-submission-stack5.csv (not yet submitted).

## Round 7: Plato's key (per-field gentf2 evidence vectors), see s6e12-keys/RESULTS.md
Stacking gentf2's 39-d per-field log-likelihood-ratio key next to the 5 members: 0.83729 (base 0.83734). No win; nothing to submit.
Procrustes RealMLP -> gentf key keeps 31% of the probe signal (raw inputs: 67%), so no shared rotatable representation.

## 2026-12-07 00:10 UTC: TabPFN-4 stack member
- tp_member.py: quote 958,890 tokens. Five folds, each fit on a 100k sample. OOF AUC 0.83428 (fold range 0.8337–0.8348).
- Stack lgb_te xgb_te lgb_raw gentf2 realmlp_tok tp4: nested 0.83733, tp4 weight −0.072.
- Without tp4: 0.83734. TabPFN-4 adds no signal on top of the GBM and transformer members. No new submission; the 0.83857 checkpoint stands.
