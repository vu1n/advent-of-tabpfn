"""Build the two demo tables.
telco.csv: IBM's Telco customer churn sample (7,043 customers). 500 of them become 'current customers'
  whose Churn is blank, as it would be for people still under contract today; their real labels go to
  telco_holdout_labels.csv so we can score the agent's predictions afterwards.
bikes.csv: hourly bike rentals, Washington DC 2011-12 (OpenML 42712), with a readable date column."""
import hashlib, os, pandas as pd
from sklearn.datasets import fetch_openml
D = os.path.dirname(os.path.abspath(__file__))
t = pd.read_csv(f"{D}/telco_raw.csv")
t["TotalCharges"] = pd.to_numeric(t["TotalCharges"], errors="coerce")
current = t["customerID"].map(lambda s: int(hashlib.sha1(s.encode()).hexdigest(), 16) % 14 == 0)
t.loc[current, ["customerID", "Churn"]].to_csv(f"{D}/telco_holdout_labels.csv", index=False)
t.loc[current, "Churn"] = None
t.to_csv(f"{D}/telco.csv", index=False)
print("telco", t.shape, "current customers (Churn blank):", int(current.sum()))
b = fetch_openml(data_id=42712, as_frame=True, parser="auto")
x = b.data.copy(); x["rentals"] = pd.to_numeric(b.target)
x["year"] = x["year"].map({0: 2011, 1: 2012})
x.to_csv(f"{D}/bikes.csv", index=False)
print("bikes", x.shape)
