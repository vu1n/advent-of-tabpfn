# 90-second video: Go Big on HIGGS

**0:00 Hook (on screen: the AUC plot).** "Can a foundation model actually use ten million rows?
I gave TabPFN-4 the HIGGS physics dataset at five sizes, from 100 thousand to 10 million rows,
all in a single context."

**0:15 Setup (on screen: the setup bullets).** "Same 50k evaluation rows for every run. No
tuning, no feature engineering, one estimator. Next to it: TabPFN-3.5, and LightGBM on the same
rows."

**0:30 The curve (point at the blue line).** "TabPFN-4 keeps climbing: 0.841 at 100k, 0.855 at a
million, 0.871 at ten million. The last step, 3 to 10 million, is the biggest, so it hasn't
plateaued."

**0:50 The 10x story (point at orange).** "TabPFN-3.5 stops at about a million rows. On that
million, 4 is both better and about ten times faster."

**1:05 Against boosting (point at green).** "LightGBM on all 10 million rows lands where
TabPFN-4 is at one million, after 25 minutes of training."

**1:15 Cost and caveat.** "Above a million rows the credit quote didn't change, but the time
did: 10M took about eight minutes. And it's data-dependent. On a synthetic Kaggle set, more rows
bought nothing. Measure on your own data first. Code and numbers are in the README."
