"""Tinsel's tools: look at the table, answer lookups with SQL, and hand prediction questions to TabPFN-4.

Every tool returns a JSON-serialisable dict; the agent loop passes it back to the LLM verbatim."""
from __future__ import annotations

import json
import os
import time

import duckdb
import numpy as np
import pandas as pd

MAX_TRAIN_ROWS = 10_000_000      # TabPFN-4 context limit (API get_settings, Dec 2026)
MAX_CLASSES = 160
MAX_PREDICT_ROWS = 100_000       # Tinsel's own cap, to keep a single answer cheap
MAX_CREDITS = int(os.environ.get("TINSEL_MAX_CREDITS", "600000"))   # per predict() call, all API calls included


class Table:
    def __init__(self, path: str):
        self.path = path
        self.df = pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)
        self.con = duckdb.connect()
        self.con.register("data", self.df)

    # ---------------------------------------------------------------- describe
    def describe(self) -> dict:
        cols = []
        for c in self.df.columns:
            s = self.df[c]
            info = {"name": c, "dtype": str(s.dtype), "missing": int(s.isna().sum()), "distinct": int(s.nunique())}
            if s.dtype == object or s.nunique() <= 12:
                info["values"] = [str(v) for v in s.dropna().value_counts().index[:12]]
            else:
                info["min"], info["max"] = _py(s.min()), _py(s.max())
            cols.append(info)
        return {"table": "data", "rows": len(self.df), "columns": cols}

    # --------------------------------------------------------------------- sql
    def sql(self, query: str) -> dict:
        try:
            out = self.con.execute(query).fetchdf()
        except Exception as e:  # noqa: BLE001  (the error goes back to the model, which can fix its SQL)
            return {"error": str(e)[:500]}
        return {"rows": len(out), "result": json.loads(out.head(50).to_json(orient="records", date_format="iso")),
                "truncated": len(out) > 50}

    # ----------------------------------------------------------------- predict
    def predict(self, target: str, where: str | None = None, new_rows: list[dict] | None = None,
                exclude: list[str] | None = None, explain: bool = True, top: int = 10) -> dict:
        """Train TabPFN-4 on rows where `target` is known and predict it for the rows matching `where`
        (rows where the target is usually blank) or for hypothetical `new_rows`."""
        import tabpfn_client as tc

        df = self.df
        if target not in df.columns:
            return {"error": f"no column {target!r}; columns are {list(df.columns)}"}
        # ---- which rows to predict
        if new_rows:
            unknown = sorted({k for r in new_rows for k in r} - set(df.columns))
            if unknown:
                return {"error": f"new_rows use unknown columns {unknown}"}
            Q = pd.DataFrame(new_rows).reindex(columns=df.columns)
            qmask = None
        elif where:
            try:
                ids = self.con.execute(f"SELECT rowid FROM (SELECT row_number() OVER () - 1 AS rowid, * FROM data) WHERE {where}").fetchnumpy()["rowid"]
            except Exception as e:  # noqa: BLE001
                return {"error": f"bad where clause: {str(e)[:300]}"}
            qmask = np.zeros(len(df), bool); qmask[ids.astype(int)] = True
            Q = df[qmask]
        else:
            qmask = df[target].isna().to_numpy()
            Q = df[qmask]
        if len(Q) == 0:
            return {"error": "no rows to predict: give `where` or `new_rows`"}
        if len(Q) > MAX_PREDICT_ROWS:
            return {"error": f"{len(Q):,} rows to predict; Tinsel's cap is {MAX_PREDICT_ROWS:,}"}
        # ---- training rows: target known, not being predicted
        T = df[df[target].notna() & (~qmask if qmask is not None else True)]
        checks = []
        if len(T) < 20:
            return {"error": f"only {len(T)} rows with a known {target}: too few to learn from"}
        if len(T) > MAX_TRAIN_ROWS:
            T = T.sample(MAX_TRAIN_ROWS, random_state=0)
            checks.append(f"subsampled training rows to TabPFN-4's {MAX_TRAIN_ROWS:,} limit")
        # ---- task type
        y = T[target]
        is_clf = y.dtype == object or y.dtype == bool or (y.nunique() <= 10 and np.allclose(y, np.round(y)))
        if is_clf and y.nunique() > MAX_CLASSES:
            return {"error": f"{target} has {y.nunique()} classes; TabPFN handles up to {MAX_CLASSES}"}
        task = "classification" if is_clf else "regression"
        checks.append(f"{task}: {target} has {y.nunique()} distinct values in {len(T):,} training rows")
        # ---- features: drop the target, excluded columns, and ID-like columns (unique per row, no signal)
        drop = {target, *(exclude or [])}
        id_cols = [c for c in df.columns if c not in drop and df[c].dtype == object and df[c].nunique() > 0.9 * len(df)]
        if id_cols:
            checks.append(f"dropped ID-like columns {id_cols}")
        feats = [c for c in df.columns if c not in drop and c not in id_cols]
        Xtr, Xq = T[feats], Q[feats]
        # ---- holdout check + permutation importance, all in one extra predict call
        rng = np.random.default_rng(0)
        h = rng.permutation(len(T))[: min(1000, len(T) // 5)]
        hmask = np.zeros(len(T), bool); hmask[h] = True
        Xh, yh, Xfit, yfit = Xtr[hmask], y[hmask], Xtr[~hmask], y[~hmask]
        blocks = [Xh] + ([_permuted(Xh, c, rng) for c in feats] if explain else [])
        Xcheck = pd.concat(blocks, ignore_index=True)
        tc.set_access_token(os.environ["TABPFN_TOKEN"])
        quote = (tc.estimate_cost(Xfit, Xcheck).estimated_cost + tc.estimate_cost(Xtr, Xq).estimated_cost)
        if quote > MAX_CREDITS:
            return {"error": f"would cost ~{quote:,} TabPFN credits, over the {MAX_CREDITS:,} cap (TINSEL_MAX_CREDITS)"}
        Model = tc.TabPFNClassifier if is_clf else tc.TabPFNRegressor
        t0 = time.time()
        m = Model(); m.fit(Xfit, yfit.astype(str) if is_clf else yfit)
        if is_clf:
            P = m.predict_proba(Xcheck); classes = [str(c) for c in m.classes_]
            score = lambda p: _clf_score(yh.astype(str).to_numpy(), p, classes)  # noqa: E731
        else:
            P = m.predict(Xcheck)
            score = lambda p: _reg_score(yh.to_numpy(), p)  # noqa: E731
        n = len(Xh)
        base = score(P[:n])
        importance = []
        if explain:
            key = "roc_auc" if "roc_auc" in base else ("accuracy" if is_clf else "mae")
            for i, c in enumerate(feats):
                s = score(P[n * (i + 1): n * (i + 2)])
                drop_ = (base[key] - s[key]) if key != "mae" else (s[key] - base[key])
                importance.append((c, drop_))
            importance.sort(key=lambda t: -t[1])
        holdout = {"rows": n, **base, "baseline": _baseline(yfit, yh, is_clf)}
        # ---- the real fit: all known rows
        m = Model(); m.fit(Xtr, y.astype(str) if is_clf else y)
        out = Q.copy()
        if is_clf:
            pq = m.predict_proba(Xq); classes = [str(c) for c in m.classes_]
            for j, c in enumerate(classes):
                out[f"p_{c}"] = pq[:, j].round(3)
            pos = _positive(classes)
            sort_col = f"p_{pos}"
            summary = {"predicted_class_counts": pd.Series(np.array(classes)[pq.argmax(1)]).value_counts().to_dict(),
                       "mean_probability": {c: round(float(pq[:, j].mean()), 3) for j, c in enumerate(classes)}}
        else:
            q10, q50, q90 = m.predict(Xq, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
            out["pred_median"], out["pred_p10"], out["pred_p90"] = np.round(q50, 2), np.round(q10, 2), np.round(q90, 2)
            sort_col = "pred_median"
            summary = {"sum_of_medians": round(float(np.sum(q50)), 2), "mean_median": round(float(np.mean(q50)), 2)}
        # show an ID column if the table has one, even when it was excluded as a feature
        ids = [c for c in df.columns if c != target and df[c].dtype == object and df[c].nunique() == len(df)][:1]
        show = ids + [c for c in out.columns if c.startswith(("p_", "pred_"))]
        show += [c for c, _ in importance[:3] if c not in show]
        top_rows = out.sort_values(sort_col, ascending=False)[show].head(top)
        os.makedirs("predictions", exist_ok=True)
        pred_file = f"predictions/{target}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
        out[ids + [c for c in out.columns if c.startswith(("p_", "pred_"))] + [c for c in feats if c not in ids]].to_csv(pred_file, index=False)
        return {
            "task": task, "target": target, "rows_predicted": len(Q), "training_rows": len(T), "features": len(feats),
            "checks": checks, "holdout_check": holdout,
            "feature_importance": [{"feature": c, "score_drop_when_shuffled": round(float(d), 4)} for c, d in importance[:8]],
            "summary": summary, f"top_{top}_by_{sort_col}": json.loads(top_rows.to_json(orient="records")),
            "all_predictions_file": pred_file, "tabpfn_credits_quoted": int(quote), "seconds": round(time.time() - t0, 1),
        }


def _py(v):
    return v.item() if hasattr(v, "item") else v


def _permuted(X: pd.DataFrame, col: str, rng) -> pd.DataFrame:
    Y = X.copy(); Y[col] = rng.permutation(Y[col].to_numpy()); return Y


def _positive(classes: list[str]) -> str:
    for p in ("Yes", "yes", "True", "true", "1"):
        if p in classes:
            return p
    return classes[-1]


def _clf_score(y, P, classes) -> dict:
    from sklearn.metrics import roc_auc_score
    out = {"accuracy": round(float(np.mean(np.array(classes)[P.argmax(1)] == y)), 4)}
    if len(classes) == 2 and len(set(y)) == 2:
        out["roc_auc"] = round(float(roc_auc_score(y == _positive(classes), P[:, classes.index(_positive(classes))])), 4)
    return out


def _reg_score(y, p) -> dict:
    return {"mae": round(float(np.mean(np.abs(y - p))), 3), "rmse": round(float(np.sqrt(np.mean((y - p) ** 2))), 3)}


def _baseline(yfit, yh, is_clf) -> dict:
    if is_clf:
        return {"accuracy_of_always_majority": round(float(np.mean(yh.astype(str) == str(yfit.mode()[0]))), 4)}
    return {"mae_of_always_mean": round(float(np.mean(np.abs(yh - yfit.mean()))), 3)}
