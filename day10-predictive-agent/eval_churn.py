"""Score Tinsel's churn predictions for the 'current customers' against their real (hidden) labels."""
import glob, sys, pandas as pd
from sklearn.metrics import roc_auc_score
f = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("predictions/Churn_*.csv"))[-1]
m = pd.read_csv(f).merge(pd.read_csv("data/telco_holdout_labels.csv"), on="customerID")
y = m["Churn"] == "Yes"; top = m.sort_values("p_Yes", ascending=False).index
print(f"{len(m)} current customers, {y.sum()} actually left (base rate {y.mean():.1%}); ROC AUC {roc_auc_score(y, m['p_Yes']):.3f}")
for k in (10, 50, 100):
    print(f"top {k} by predicted risk: {int(y[top[:k]].sum())} actually left")
