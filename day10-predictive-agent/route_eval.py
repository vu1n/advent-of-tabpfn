"""Routing benchmark: 24 hand-labelled questions over the two demo tables. Only the routing step runs
(one LLM call each), so no TabPFN credits are used. Writes transcripts/route_eval.json."""
import json, sys
from tinsel.agent import route_only, MODEL
Q = [  # (table, question, expected route)
    ("telco", "How many customers do we have?", "lookup"),
    ("telco", "What is the average monthly charge for fiber optic customers?", "lookup"),
    ("telco", "Which payment method has the highest churn rate?", "lookup"),
    ("telco", "How many senior citizens churned last period?", "lookup"),
    ("telco", "List the 5 customers with the highest total charges.", "lookup"),
    ("telco", "What share of month-to-month customers use paperless billing?", "lookup"),
    ("telco", "Which of our current customers are most likely to leave?", "prediction"),
    ("telco", "Will customer 5192-EBGOV churn?", "prediction"),
    ("telco", "How many of the customers with unknown churn status do we expect to lose?", "prediction"),
    ("telco", "Would a new customer on a two-year contract with DSL and tech support be likely to churn?", "prediction"),
    ("telco", "What would a new fiber customer with streaming TV and movies probably pay per month?", "prediction"),
    ("telco", "Are our fiber optic customers leaving?", "ambiguous"),
    ("telco", "Is tech support keeping customers?", "ambiguous"),
    ("bikes", "How many bikes were rented in total in 2012?", "lookup"),
    ("bikes", "Which hour of the day has the most rentals on average?", "lookup"),
    ("bikes", "What was the busiest single hour on record?", "lookup"),
    ("bikes", "How do rentals on rainy days compare with clear days?", "lookup"),
    ("bikes", "How many rentals did we get on working days in July 2011?", "lookup"),
    ("bikes", "How many bikes should we expect at 5pm on a sunny Friday in June 2012 at 28 degrees?", "prediction"),
    ("bikes", "If it snows heavily on a winter Saturday morning, how many rentals would we get at 10am?", "prediction"),
    ("bikes", "What will demand look like at 8am on a working day next spring if the weather is misty?", "prediction"),
    ("bikes", "How many bikes do we need at 6pm on a hot humid August weekday?", "prediction"),
    ("bikes", "Does the weather matter for rentals?", "ambiguous"),
    ("bikes", "Will rentals be high on holidays?", "ambiguous"),
]
res = []
for t, q, want in Q:
    r = route_only(f"data/{t}.csv", q) or {}
    got = r.get("kind")
    res.append(dict(table=t, question=q, expected=want, got=got, reason=r.get("reason"), target=r.get("target_column")))
    print(f"{'OK ' if got == want else 'XX '} {want:10s} {str(got):10s} {q}")
ok = sum(r["expected"] == r["got"] for r in res)
strict = sum(r["expected"] == r["got"] for r in res if r["expected"] != "ambiguous")
print(f"\n{ok}/{len(res)} match; {strict}/{sum(r['expected'] != 'ambiguous' for r in res)} on the clear-cut questions; model {MODEL}")
json.dump({"model": MODEL, "results": res}, open("transcripts/route_eval.json", "w"), indent=1)
