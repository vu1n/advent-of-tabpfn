"""GPU stack members for Kaggle Playground S6E12 (employee attrition, ROC AUC), run on Modal.

Folds: StratifiedKFold(5, shuffle=True, random_state=42) over train.csv in file order
(precomputed into folds.npy). Each member writes OOF predictions for train and the mean of the
five fold models' predictions for test.

  modal run gpu_members.py --member ftt
  modal run gpu_members.py --member realmlp
  modal run gpu_members.py --member tabpfn_ft --folds 0        # pilot one fold
"""

from __future__ import annotations

import json
import os
import time

import modal

APP = "s6e12-gpu-members"
VOL = modal.Volume.from_name("s6e12-advent", create_if_missing=True)
MNT = os.environ.get("S6_MNT", "/vol")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "numpy<2.3",
        "pandas",
        "pyarrow",
        "scikit-learn",
        "pytabkit==1.8.0",
        "tabpfn==10.3.0",
        "huggingface_hub",
    )
    .env({"HF_HOME": f"{MNT}/hf", "TABPFN_MODEL_CACHE_DIR": f"{MNT}/tabpfn_ckpt"})
)
app = modal.App(APP, image=image)

TARGET = "attrition"
CATS = ["gender", "marital_status", "education_level", "department", "job_role", "work_mode",
        "uses_ai_tools_at_work"]


def load():
    import numpy as np
    import pandas as pd

    tr = pd.read_csv(f"{MNT}/data/train.csv")
    te = pd.read_csv(f"{MNT}/data/test.csv")
    y = (tr[TARGET] == "Yes").astype(int).values
    folds = np.load(f"{MNT}/data/folds.npy")
    feats = [c for c in tr.columns if c not in ("id", TARGET)]
    return tr[feats].copy(), te[feats].copy(), y, folds, feats


# --------------------------------------------------------------------------------------------
# Field-token transformer: every field value is a token (per-field vocabulary), numeric fields
# also carry their scaled value. Optional "generative" auxiliary loss: masked-field prediction.
# --------------------------------------------------------------------------------------------

def ftt_tokens(Xtr, Xte, feats, min_count=3):
    import numpy as np
    import pandas as pd

    both = pd.concat([Xtr, Xte], axis=0, ignore_index=True)
    ids = np.zeros((len(both), len(feats)), dtype=np.int64)
    nums = np.zeros((len(both), len(feats)), dtype=np.float32)
    offsets, sizes = [], []
    off = 0
    for j, c in enumerate(feats):
        s = both[c].astype(str)
        vc = s.value_counts()
        keep = vc[vc >= min_count].index
        m = {v: i + 1 for i, v in enumerate(keep)}  # 0 = rare/unknown
        ids[:, j] = s.map(m).fillna(0).astype(np.int64).values + off
        offsets.append(off)
        sizes.append(len(keep) + 1)
        off += len(keep) + 1
        if c not in CATS:
            v = both[c].astype(float).values
            nums[:, j] = (v - v.mean()) / (v.std() + 1e-9)
    n = len(Xtr)
    return ids[:n], ids[n:], nums[:n], nums[n:], np.array(offsets), np.array(sizes), off


@app.function(gpu="L4", volumes={MNT: VOL}, timeout=3600)
def ftt_fold(fold: int, cfg: dict):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score

    seed = cfg.get("seed", 0)
    torch.manual_seed(seed + fold)
    np.random.seed(seed + fold)
    Xtr, Xte, y, folds, feats = load()
    ids_tr, ids_te, num_tr, num_te, offsets, sizes, vocab = ftt_tokens(Xtr, Xte, feats,
                                                                      cfg.get("min_count", 3))
    numeric_mask = torch.tensor([c not in CATS for c in feats], dtype=torch.float32)
    tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = cfg.get("d", 96)
    L = len(feats)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.num_w = nn.Parameter(torch.randn(L, d) * 0.02)
            self.num_b = nn.Parameter(torch.zeros(L, d))
            self.mask_tok = nn.Parameter(torch.randn(L, d) * 0.02)
            self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            layer = nn.TransformerEncoderLayer(d, cfg.get("heads", 4), cfg.get("ff", 2 * d),
                                               cfg.get("drop", 0.1), batch_first=True,
                                               norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, cfg.get("layers", 3))
            self.norm = nn.LayerNorm(d)
            self.head = nn.Linear(d, 1)
            self.gen_head = nn.Linear(d, vocab)  # predicts masked field values

        def forward(self, ids, num, mask=None):
            nm = numeric_mask.to(ids.device)
            tok = self.emb(ids) + nm[None, :, None] * (num[..., None] * self.num_w + self.num_b)
            if mask is not None:
                tok = torch.where(mask[..., None], self.mask_tok[None].expand_as(tok), tok)
            h = torch.cat([self.cls.expand(len(ids), -1, -1), tok], 1)
            h = self.norm(self.enc(h))
            return self.head(h[:, 0]).squeeze(-1), h[:, 1:]

    net = Net().to(dev)
    gen_w = cfg.get("gen_weight", 0.0)
    epochs, bs = cfg.get("epochs", 12), cfg.get("bs", 2048)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.get("lr", 5e-4), weight_decay=cfg.get("wd", 1e-5))
    steps = epochs * int(np.ceil(len(tr_idx) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.get("lr", 5e-4), total_steps=steps,
                                                pct_start=0.1)
    T = lambda a: torch.as_tensor(a).to(dev)  # noqa: E731
    I_tr, N_tr, Y = T(ids_tr), T(num_tr), T(y.astype(np.float32))
    I_te, N_te = T(ids_te), T(num_te)
    # field-local vocab ranges for the generative loss
    lo = torch.as_tensor(offsets, device=dev)
    hi = lo + torch.as_tensor(sizes, device=dev)
    col = torch.arange(vocab, device=dev)
    field_of_vocab = (col[None, :] >= lo[:, None]) & (col[None, :] < hi[:, None])  # L x V

    def predict(I, N):
        net.eval()
        out = []
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16):
            for s in range(0, len(I), 16384):
                out.append(net(I[s:s + 16384], N[s:s + 16384])[0].float())
        net.train()
        return torch.sigmoid(torch.cat(out)).cpu().numpy()

    log = []
    tr_t = torch.as_tensor(tr_idx, device=dev)
    for ep in range(epochs):
        perm = tr_t[torch.randperm(len(tr_t), device=dev)]
        t0, tot = time.time(), 0.0
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]
            ids, num = I_tr[b], N_tr[b]
            mask = None
            if gen_w > 0:
                mask = torch.rand(ids.shape, device=dev) < cfg.get("mask_p", 0.15)
            with torch.autocast(dev, dtype=torch.bfloat16):
                logit, h = net(ids, num, mask)
                loss = F.binary_cross_entropy_with_logits(logit.float(), Y[b])
                if gen_w > 0 and mask.any():
                    hm = h[mask]  # (M, d)
                    fm = mask.nonzero()[:, 1]
                    lg = net.gen_head(hm).float()
                    lg = lg.masked_fill(~field_of_vocab[fm], -1e4)
                    loss = loss + gen_w * F.cross_entropy(lg, ids[mask])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        if cfg.get("eval_every_epoch", True) or ep == epochs - 1:
            pv = predict(I_tr[torch.as_tensor(va_idx, device=dev)], N_tr[torch.as_tensor(va_idx, device=dev)])
            auc = roc_auc_score(y[va_idx], pv)
            log.append((ep, tot / len(tr_idx), auc, time.time() - t0))
            print(f"fold {fold} ep {ep} loss {tot/len(tr_idx):.4f} val_auc {auc:.5f} {time.time()-t0:.0f}s",
                  flush=True)
    # final-epoch model (fixed schedule, no selection on the validation fold)
    pv = predict(I_tr[torch.as_tensor(va_idx, device=dev)], N_tr[torch.as_tensor(va_idx, device=dev)])
    pt = predict(I_te, N_te)
    return {"fold": fold, "va_idx": va_idx, "oof": pv, "test": pt, "log": log}



# --------------------------------------------------------------------------------------------
# Generative field-token transformer: class-conditional any-order autoregressive likelihood
# over field tokens (class token first). Score = mean over field orders of
# log p(x | y=1) - log p(x | y=0); probability = sigmoid(score + prior log-odds).
# Tokenization follows the public S6E12 design: small-vocab fields as exact values,
# others split into whole part + tenths digit, monthly_income as 64 quantiles + tail digits.
# --------------------------------------------------------------------------------------------

def gen_tokenize(Xfit, Xall_list, max_vocab=128, min_count=12):
    import numpy as np
    import pandas as pd

    schema = []
    for c in Xfit.columns:
        col = Xfit[c]
        if c in CATS:
            schema.append((c, "cat", None))
        elif c == "monthly_income" or col.nunique() >= max_vocab:
            cuts = np.unique(col.quantile(np.linspace(0, 1, 65)))[1:-1]
            schema.append((c, "quantile", cuts))
            schema.append((c, "income_tail" if c == "monthly_income" else "decimal", None))
        else:
            schema.append((c, "whole", None))
            if ((col * 10).round() % 10 != 0).any():
                schema.append((c, "decimal", None))

    def view(X, spec):
        c, kind, cuts = spec
        if kind == "cat":
            return X[c].astype(str).to_numpy()
        v = X[c].astype(float).to_numpy()
        if kind == "quantile":
            return np.searchsorted(cuts, v, side="right").astype(str)
        sc = np.rint(10 * v).astype(np.int64)
        return {"whole": sc // 10, "decimal": sc % 10, "income_tail": (sc // 10) % 100}[kind].astype(str)

    vocabs = []
    for spec in schema:
        vals, cnt = np.unique(view(Xfit, spec), return_counts=True)
        order = np.argsort(-cnt, kind="stable")[: max_vocab - 1]
        vocabs.append(pd.Index([vals[i] for i in order if cnt[i] >= min_count]))
    outs = []
    for X in Xall_list:
        outs.append(np.column_stack([(v.get_indexer(view(X, s)) + 1).astype(np.int64)
                                     for s, v in zip(schema, vocabs)]))
    return outs, [len(v) + 1 for v in vocabs]


@app.function(gpu="L4", volumes={MNT: VOL}, timeout=3 * 3600)
def gentf_fold(fold: int, cfg: dict):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from sklearn.metrics import roc_auc_score

    seed = cfg.get("seed", 42) + fold
    torch.manual_seed(seed)
    Xtr, Xte, y, folds, feats = load()
    tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]
    (T_fit, T_va, T_te), sizes = gen_tokenize(Xtr.iloc[tr_idx], [Xtr.iloc[tr_idx], Xtr.iloc[va_idx], Xte],
                                              cfg.get("max_vocab", 128), cfg.get("min_count", 12))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    W, H, NL, DR = cfg.get("width", 64), cfg.get("heads", 4), cfg.get("layers", 4), cfg.get("drop", 0.05)
    nF = len(sizes)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1 = nn.LayerNorm(W)
            self.qkv = nn.Linear(W, 3 * W)
            self.proj = nn.Linear(W, W)
            self.mlp = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, 2 * W), nn.GELU(),
                                     nn.Linear(2 * W, W), nn.Dropout(DR))

        def forward(self, x):
            B, L, _ = x.shape
            q, k, v = self.qkv(self.n1(x)).reshape(B, L, 3, H, -1).permute(2, 0, 3, 1, 4).unbind()
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                               dropout_p=DR if self.training else 0.0)
            x = x + self.proj(a.transpose(1, 2).reshape(B, L, W))
            return x + self.mlp(x)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.stride = max(sizes)
            self.value = nn.Embedding(nF * self.stride, W)
            self.cond = nn.Embedding(2, W)
            self.next_field = nn.Embedding(nF, W)
            self.blocks = nn.Sequential(*(Block() for _ in range(NL)))
            self.head = nn.Sequential(nn.LayerNorm(W), nn.Linear(W, self.stride))
            self.register_buffer("sizes", torch.tensor(sizes))
            self.register_buffer("tok", torch.arange(self.stride))

        def forward(self, vals, lab, order):
            prev = vals[:, order[:-1]] + order[:-1] * self.stride
            h = torch.cat([self.cond(lab)[:, None], self.value(prev)], 1)
            h = self.blocks(h)
            lg = self.head(h + self.next_field(order)[None]).float()
            return lg.masked_fill(~(self.tok[None, :] < self.sizes[order, None]), float("-inf"))

    net = Net().to(dev)
    epochs, bs = cfg.get("epochs", 20), cfg.get("bs", 768)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 0.01))
    steps = epochs * ((len(tr_idx) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    # fp16 like the reference: the score is a small difference of two summed log-likelihoods,
    # and bf16 logit rounding drowns it (pilot fold 0 with bf16: AUC 0.616).
    amp_dt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[cfg.get("amp", "fp16")]
    amp = dict(device_type=dev, dtype=amp_dt, enabled=amp_dt != torch.float32)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dt == torch.float16)
    tok = torch.as_tensor(T_fit, device=dev)
    tgt = torch.as_tensor(y[tr_idx], device=dev)

    rng = np.random.default_rng(seed + 730)
    orders = torch.as_tensor(np.stack([np.arange(nF)] + [rng.permutation(nF) for _ in range(cfg.get("orders", 8) - 1)]),
                             device=dev)

    @torch.inference_mode()
    def margin(T):
        net.eval()
        out = np.empty(len(T))
        pb = cfg.get("pred_bs", 4096)
        for s in range(0, len(T), pb):
            rows = torch.as_tensor(T[s:s + pb], device=dev)
            pair = torch.cat([rows, rows])
            labs = torch.arange(2, device=dev).repeat_interleave(len(rows))
            agg = torch.zeros(len(rows), device=dev)
            for o in orders:
                with torch.autocast(**amp):
                    lg = net(pair, labs, o)
                sc = lg.log_softmax(-1).gather(-1, pair[:, o, None]).squeeze(-1).sum(-1)
                neg, pos = sc.chunk(2)
                agg += pos - neg
            out[s:s + len(rows)] = (agg / len(orders)).cpu().numpy()
        net.train()
        return out

    prior = np.log(y[tr_idx].mean() / (1 - y[tr_idx].mean()))
    log = []
    for ep in range(epochs):
        t0 = time.time()
        perm = torch.randperm(len(tok), device=dev)
        tot = torch.zeros((), device=dev)
        for b in perm.split(bs):
            o = torch.randperm(nF, device=dev)
            v = tok[b]
            with torch.autocast(**amp):
                lg = net(v, tgt[b], o)
                loss = F.cross_entropy(lg.flatten(0, 1), v[:, o].flatten())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.detach() * len(b)
        msg = f"fold {fold} ep {ep} nll {float(tot)/len(tok):.5f} {time.time()-t0:.0f}s"
        ev = cfg.get("eval_every", 5)
        if ev and ((ep + 1) % ev == 0) and ep < epochs - 1:
            sub = va_idx[:: cfg.get("eval_stride", 4)]
            m = margin(T_va[:: cfg.get("eval_stride", 4)])
            auc = roc_auc_score(y[sub], m)
            msg += f" val_auc(sub) {auc:.5f}"
            log.append((ep, auc))
        print(msg, flush=True)
    mv, mt = margin(T_va), margin(T_te)
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    auc = roc_auc_score(y[va_idx], mv)
    print(f"fold {fold} gentf val_auc {auc:.5f}", flush=True)
    log.append(("final", auc))
    return {"fold": fold, "va_idx": va_idx, "oof": sig(mv + prior), "test": sig(mt + prior), "log": log}

# --------------------------------------------------------------------------------------------
# RealMLP (pytabkit). Numerics stay numeric; categoricals as categories. Optionally every
# numeric column is duplicated as a categorical "value token" (per-value effects).
# --------------------------------------------------------------------------------------------

@app.function(gpu="L4", volumes={MNT: VOL}, timeout=3 * 3600)
def realmlp_fold(fold: int, cfg: dict):
    import numpy as np
    import pandas as pd
    from pytabkit import RealMLP_TD_Classifier
    from sklearn.metrics import roc_auc_score

    Xtr, Xte, y, folds, feats = load()
    cat_cols = list(CATS)
    for X in (Xtr, Xte):
        for c in CATS:
            X[c] = X[c].astype(str)
    if cfg.get("value_tokens", False):
        both = pd.concat([Xtr, Xte])
        for c in feats:
            if c in CATS:
                continue
            vc = both[c].value_counts()
            keep = set(vc[vc >= cfg.get("min_count", 20)].index)
            for X in (Xtr, Xte):
                X[c + "_tok"] = X[c].where(X[c].isin(keep), -999).astype(str)
            cat_cols.append(c + "_tok")
    for X in (Xtr, Xte):
        for c in cat_cols:
            X[c] = X[c].astype("category")
    cats_union = {c: sorted(set(Xtr[c].cat.categories) | set(Xte[c].cat.categories)) for c in cat_cols}
    for X in (Xtr, Xte):
        for c in cat_cols:
            X[c] = X[c].cat.set_categories(cats_union[c])
    tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]
    params = dict(device=cfg.get("device", "cuda"), random_state=cfg.get("seed", 0) + fold, verbosity=1,
                  val_metric_name="1-auc_ovr", n_epochs=cfg.get("n_epochs", 64),
                  batch_size=cfg.get("bs", 1024), lr=cfg.get("lr", 0.04),
                  hidden_sizes=cfg.get("hidden_sizes", [512, 256, 128]),
                  embedding_size=cfg.get("embedding_size", 8), use_ls=False,
                  p_drop=cfg.get("p_drop", 0.15), wd=cfg.get("wd", 0.0),
                  n_ens=cfg.get("n_ens", 1), val_fraction=cfg.get("val_fraction", 0.1))
    m = RealMLP_TD_Classifier(**params)
    t0 = time.time()
    m.fit(Xtr.iloc[tr_idx].reset_index(drop=True), y[tr_idx], cat_col_names=cat_cols)
    pv = m.predict_proba(Xtr.iloc[va_idx].reset_index(drop=True))[:, 1]
    pt = m.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(y[va_idx], pv)
    print(f"fold {fold} realmlp val_auc {auc:.5f} {time.time()-t0:.0f}s", flush=True)
    return {"fold": fold, "va_idx": va_idx, "oof": pv, "test": pt, "log": [(auc, time.time() - t0)]}


PUBLIC_REALMLP = {
    "n_ens": 8, "n_epochs": 3, "batch_size": 288, "use_early_stopping": False,
    "lr": 0.073, "wd": 0.038, "sq_mom": 0.988, "lr_sched": "flat_anneal", "wd_sched": "cos_log_15",
    "first_layer_lr_factor": 0.25, "embedding_size": 5, "max_one_hot_cat_size": 16,
    "hidden_sizes": [512, 256, 128], "act": "silu", "p_drop": 0.05, "p_drop_sched": "pow5",
    "plr_hidden_1": 16, "plr_hidden_2": 8, "plr_act_name": "gelu", "plr_lr_factor": 0.1151,
    "plr_sigma": 0.75, "ls_eps": 0.01, "ls_eps_sched": "sqrt_cos", "add_front_scale": False,
    "bias_init_mode": "neg-uniform-dynamic-2",
    "tfms": ["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"],
}


@app.function(gpu="L4", volumes={MNT: VOL}, timeout=3 * 3600)
def realmlp_tok_fold(fold: int, cfg: dict):
    """RealMLP with value-token categoricals (floor of each numeric), a 400-bin income
    quantile token, and in-fold sklearn TargetEncoder features (public S6E12 recipe)."""
    import numpy as np
    import pandas as pd
    from pytabkit import RealMLP_TD_Classifier
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import KBinsDiscretizer, TargetEncoder

    Xtr, Xte, y, folds, feats = load()
    nums = [c for c in feats if c not in CATS]
    for X in (Xtr, Xte):
        for c in CATS:
            X[c] = X[c].astype(str)
    tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]
    A, V, T = Xtr.iloc[tr_idx].copy(), Xtr.iloc[va_idx].copy(), Xte.copy()
    for c in nums:
        codes, uniq = np.floor(A[c]).factorize()
        m = {u: i for i, u in enumerate(uniq)}
        A[c + "_cat_"] = codes
        for X in (V, T):
            X[c + "_cat_"] = np.floor(X[c]).map(m).fillna(-1).astype("int32")
    kb = KBinsDiscretizer(n_bins=400, encode="ordinal", strategy="quantile", subsample=None)
    A["mi_bin_"] = kb.fit_transform(A[["monthly_income"]]).ravel().astype("int32")
    for X in (V, T):
        X["mi_bin_"] = kb.transform(X[["monthly_income"]]).ravel().astype("int32")
    te_cols = ["age", "job_level", "monthly_income", "stock_option_level", "salary_hike_pct_cat_",
               "years_at_company_cat_", "total_working_years_cat_", "years_since_promotion_cat_",
               "num_prior_companies", "commute_minutes", "overtime_hours_per_week",
               "overtime_hours_per_week_cat_", "business_travel_days_per_year", "training_hours",
               "manager_support_score", "manager_support_score_cat_", "burnout_score", "burnout_score_cat_",
               "engagement_score", "engagement_score_cat_", "work_life_balance_score",
               "work_life_balance_score_cat_", "performance_rating", "last_review_score",
               "last_review_score_cat_", "perceived_ai_job_risk", "perceived_ai_job_risk_cat_",
               *CATS, "mi_bin_"]
    if cfg.get("te", True):
        te = TargetEncoder(cv=5, smooth="auto", shuffle=True, random_state=42)
        names = [f"_{c}TE" for c in te_cols]
        A[names] = te.fit_transform(A[te_cols], y[tr_idx])
        V[names] = te.transform(V[te_cols])
        T[names] = te.transform(T[te_cols])
    cat_cols = list(CATS) + [c + "_cat_" for c in nums] + ["mi_bin_"]
    for c in cat_cols:
        cats = sorted(set(A[c]) | set(V[c]) | set(T[c]))
        for X in (A, V, T):
            X[c] = pd.Categorical(X[c], categories=cats)
    params = dict(PUBLIC_REALMLP)
    params.update(cfg.get("params", {}))
    m = RealMLP_TD_Classifier(device=cfg.get("device", "cuda"), random_state=cfg.get("seed", 42) + fold,
                              verbosity=0, val_metric_name="1-auc_ovr",
                              val_fraction=cfg.get("val_fraction", 0.05), **params)
    t0 = time.time()
    m.fit(A.reset_index(drop=True), y[tr_idx], cat_col_names=cat_cols)
    pv = m.predict_proba(V.reset_index(drop=True))[:, 1]
    pt = m.predict_proba(T)[:, 1]
    auc = roc_auc_score(y[va_idx], pv)
    print(f"fold {fold} realmlp_tok val_auc {auc:.5f} {time.time()-t0:.0f}s", flush=True)
    return {"fold": fold, "va_idx": va_idx, "oof": pv, "test": pt, "log": [(auc, time.time() - t0)]}


# --------------------------------------------------------------------------------------------
# TabPFN 3.5 (open weights) fine-tuned on the fold's training rows.
# --------------------------------------------------------------------------------------------

@app.function(gpu="H100", volumes={MNT: VOL}, timeout=4 * 3600)
def tabpfn_ft_fold(fold: int, cfg: dict):
    import numpy as np
    import torch
    from sklearn.metrics import roc_auc_score
    from tabpfn.constants import ModelVersion
    from tabpfn.finetuning import FinetunedTabPFNClassifier

    # Pre-fetch the public open-weights checkpoint into the cache dir (license already accepted
    # on the Prior Labs account), so tabpfn finds it locally and skips its interactive auth flow.
    from huggingface_hub import hf_hub_download
    ck = os.environ["TABPFN_MODEL_CACHE_DIR"]
    if not os.path.exists(f"{ck}/tabpfn-v3.5-20260909.safetensors"):
        hf_hub_download("Prior-Labs/tabpfn_3_5", "tabpfn-v3.5-20260909.safetensors", local_dir=ck)
        VOL.commit()
    Xtr, Xte, y, folds, feats = load()
    for c in CATS:
        codes = {v: i for i, v in enumerate(sorted(set(Xtr[c].astype(str)) | set(Xte[c].astype(str))))}
        Xtr[c] = Xtr[c].astype(str).map(codes)
        Xte[c] = Xte[c].astype(str).map(codes)
    cat_idx = [feats.index(c) for c in CATS]
    Xtr_np, Xte_np = Xtr.values.astype(np.float32), Xte.values.astype(np.float32)
    tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]
    out_dir = f"{MNT}/tabpfn_ft_ckpt/{cfg.get('tag', 'v1')}/fold{fold}"
    os.makedirs(out_dir, exist_ok=True)
    clf = FinetunedTabPFNClassifier(
        device="cuda",
        model_version=ModelVersion.V3_5,
        epochs=cfg.get("epochs", 30),
        time_limit=cfg.get("time_limit", 1500),
        learning_rate=cfg.get("lr", 1e-5),
        validation_split_ratio=cfg.get("val_ratio", 0.04),
        n_finetune_ctx_plus_query_samples=cfg.get("ctx_plus_query", 20_000),
        finetune_ctx_query_split_ratio=cfg.get("query_ratio", 0.2),
        n_inference_subsample_samples=cfg.get("inference_ctx", 50_000),
        n_estimators_finetune=cfg.get("n_est_ft", 1),
        n_estimators_validation=cfg.get("n_est_val", 1),
        n_estimators_final_inference=cfg.get("n_est_final", 4),
        early_stopping_patience=cfg.get("patience", 4),
        random_state=fold,
        save_checkpoint_interval=None,
        extra_classifier_kwargs={"categorical_features_indices": cat_idx,
                                 "ignore_pretraining_limits": True},
    )
    t0 = time.time()
    if cfg.get("base_only", False):
        from tabpfn import TabPFNClassifier
        rng = np.random.default_rng(fold)
        sub = rng.choice(tr_idx, size=min(cfg.get("inference_ctx", 50_000), len(tr_idx)), replace=False)
        clf = TabPFNClassifier.create_default_for_version(
                               ModelVersion.V3_5, device="cuda",
                               n_estimators=cfg.get("n_est_final", 4),
                               categorical_features_indices=cat_idx, ignore_pretraining_limits=True)
        clf.fit(Xtr_np[sub], y[sub])
    else:
        from pathlib import Path
        clf.fit(Xtr_np[tr_idx], y[tr_idx], output_dir=Path(out_dir))
    fit_s = time.time() - t0

    def pp(X):
        out = []
        with torch.no_grad():
            for s in range(0, len(X), cfg.get("pred_chunk", 50_000)):
                out.append(clf.predict_proba(X[s:s + cfg.get("pred_chunk", 50_000)])[:, 1])
        return np.concatenate(out)

    pv = pp(Xtr_np[va_idx])
    auc = roc_auc_score(y[va_idx], pv)
    print(f"fold {fold} tabpfn35 val_auc {auc:.5f} fit {fit_s:.0f}s", flush=True)
    pt = pp(Xte_np) if cfg.get("predict_test", True) else None
    VOL.commit()
    return {"fold": fold, "va_idx": va_idx, "oof": pv, "test": pt,
            "log": [(auc, fit_s, time.time() - t0)]}



# --------------------------------------------------------------------------------------------
# gentf2: jindata's public target-first generative field-token transformer
# (kaggle dataset jinusun/s6e12-generative-field-token-oof, gen_member_e30_s6.py, ~0.8367 OOF
# per seed). Lossless sub-tokens (one-decimal floats -> whole + tenths, income -> chunk + tail),
# D=192 x 4 layers, random field order per row. Differences from the original: no best-epoch
# selection on the validation fold (we keep the final OneCycle epoch), seed via cfg.
# --------------------------------------------------------------------------------------------

@app.function(gpu=os.environ.get("S6_GPU", "L4"), volumes={MNT: VOL}, timeout=6 * 3600)
def gentf2_fold(fold: int, cfg: dict):
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    from sklearn.metrics import roc_auc_score

    DEV = "cuda"
    seed = cfg.get("seed", 6)
    EPOCHS, D, LAYERS, HEADS = cfg.get("epochs", 30), cfg.get("d", 192), cfg.get("layers", 4), cfg.get("heads", 6)
    BS, LR, K_EVAL = cfg.get("bs", 1024), cfg.get("lr", 2e-3), cfg.get("k_eval", 8)
    tr = pd.read_csv(f"{MNT}/data/train.csv")
    te = pd.read_csv(f"{MNT}/data/test.csv")
    folds = np.load(f"{MNT}/data/folds.npy")
    y = (tr.attrition == "Yes").astype(int).values
    n = len(tr)
    F = [c for c in te.columns if c != "id"]
    al = pd.concat([tr[F], te[F]], ignore_index=True)
    FLOATS = [c for c in F if al[c].dtype.kind == "f"]
    sub_cols, field_subs = [], []
    for c in F:
        s = al[c]
        if c in FLOATS:
            v = np.round(s.values * 10).astype(np.int64)
            parts = [v // 10, v % 10]
        elif c == "monthly_income":
            v = s.values.astype(np.int64)
            five = v >= 10000
            parts = [np.where(five, v // 100, v // 10) + 100000 * five, np.where(five, v % 100, v % 10) + 1000 * five]
        else:
            parts = [pd.factorize(s.astype(str))[0]]
        pos = []
        for p in parts:
            pos.append(len(sub_cols))
            sub_cols.append(pd.factorize(p)[0])
        field_subs.append(pos)
    NS, NF = len(sub_cols), len(F)
    sizes = [int(c.max()) + 1 for c in sub_cols]
    offs = np.r_[2, 2 + np.cumsum(sizes)[:-1]]
    V = int(2 + sum(sizes))
    TOK = torch.tensor(np.stack([c + o for c, o in zip(sub_cols, offs)], 1), device=DEV)
    slot_mask = torch.full((NS, V), -1e4, device=DEV)
    for s_, (o, z) in enumerate(zip(offs, sizes)):
        slot_mask[s_, o:o + z] = 0
    FS = torch.full((NF, 2), -1, dtype=torch.long, device=DEV)
    for j, p in enumerate(field_subs):
        FS[j, :len(p)] = torch.tensor(p)
    print(f"fold {fold} seed {seed}: {NF} fields -> {NS} sub-tokens, vocab {V}", flush=True)

    def orders(B, gen=None):
        perm = torch.argsort(torch.rand(B, NF, device=DEV, generator=gen), 1)
        flat = FS[perm].reshape(B, -1)
        key = (flat < 0).long() * 1000 + torch.arange(flat.shape[1], device=DEV)
        return torch.gather(flat, 1, torch.argsort(key, 1))[:, :NS]

    class GenTF(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(V, D)
            self.slot = nn.Embedding(NS, D)
            self.pos = nn.Embedding(NS + 1, D)
            layer = nn.TransformerEncoderLayer(D, HEADS, 4 * D, cfg.get("drop", 0.1), batch_first=True,
                                               norm_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, LAYERS)
            self.norm = nn.LayerNorm(D)
            self.head = nn.Linear(D, V)
            self.register_buffer("causal", torch.triu(torch.full((NS, NS), float("-inf")), 1))

        def forward(self, rows, label, order):
            tgt = torch.gather(TOK[rows], 1, order)
            inp = torch.cat([label[:, None], tgt[:, :-1]], 1)
            h = self.tok(inp) + self.slot(order) + self.pos.weight[:NS]
            h = self.norm(self.enc(h, mask=self.causal))
            logits = self.head(h).float() + slot_mask[order]
            return -Fn.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), reduction="none").view(len(rows), NS).sum(1)

    @torch.no_grad()
    def score(net, rows, K, sd):
        net.eval()
        gen = torch.Generator(device=DEV).manual_seed(sd)
        out = np.zeros(len(rows))
        for i in range(0, len(rows), 4096):
            r = torch.tensor(rows[i:i + 4096], device=DEV)
            acc = torch.zeros(len(r), device=DEV)
            for _ in range(K):
                o = orders(len(r), gen)
                with torch.autocast("cuda", dtype=torch.float16):
                    acc += net(r, torch.ones_like(r), o) - net(r, torch.zeros_like(r), o)
            out[i:i + len(r)] = (acc / K).cpu().numpy()
        net.train()
        return out

    a, b = np.where(folds != fold)[0], np.where(folds == fold)[0]
    test_rows = n + np.arange(len(te))
    Y = torch.tensor(np.r_[y, np.zeros(len(te), int)], device=DEV)
    torch.manual_seed(seed * 100 + fold)
    net = GenTF().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * (len(a) // BS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda")
    at = torch.tensor(a, device=DEV)
    vsub = np.random.RandomState(seed * 100 + fold).choice(b, 20000, replace=False)
    prior = np.log(y[a].mean() / (1 - y[a].mean()))
    log = []
    t0 = time.time()
    for ep in range(EPOCHS):
        perm = at[torch.randperm(len(at), device=DEV)]
        for i in range(0, len(perm) - BS + 1, BS):
            r = perm[i:i + BS]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = -net(r, Y[r], orders(BS)).mean() / NS
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
        msg = f"fold {fold} seed {seed} ep {ep} loss {loss.item():.4f} {time.time()-t0:.0f}s"
        ev = cfg.get("eval_every", 5)
        if ev and (ep + 1) % ev == 0:  # monitoring only; no epoch selection
            auc = roc_auc_score(y[vsub], score(net, vsub, 2, 1))
            msg += f" mon_auc(sub) {auc:.5f}"
            log.append((ep, auc))
        print(msg, flush=True)
    pv = prior + score(net, b, K_EVAL, 13)
    pt = prior + score(net, test_rows, K_EVAL, 13)
    sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
    auc = roc_auc_score(y[b], pv)
    print(f"fold {fold} seed {seed} gentf2 val_auc {auc:.5f} {time.time()-t0:.0f}s", flush=True)
    log.append(("final", auc))
    return {"fold": fold, "va_idx": b, "oof": sig(pv), "test": sig(pt), "log": log}

FUNCS = {"realmlp_tok": realmlp_tok_fold, "ftt": ftt_fold, "gentf": gentf_fold, "realmlp": realmlp_fold, "tabpfn_ft": tabpfn_ft_fold, "gentf2": gentf2_fold}


@app.local_entrypoint()
def main(member: str, name: str = "", folds: str = "0,1,2,3,4", cfg: str = "{}",
         out: str = "/mnt/project-files/advent/s6e12-members"):
    import numpy as np
    from sklearn.metrics import roc_auc_score

    c = json.loads(cfg)
    name = name or member
    fl = [int(f) for f in folds.split(",")]
    y = np.load(os.path.join(os.path.dirname(__file__), "data", "y.npy"))
    res = list(FUNCS[member].map(fl, kwargs={"cfg": c}))
    for r in res:
        print("fold", r["fold"], "auc", roc_auc_score(y[r["va_idx"]], r["oof"]))
    if len(fl) < 5:
        os.makedirs("pilot", exist_ok=True)
        np.save(f"pilot/{name}.npy", np.array(res, dtype=object), allow_pickle=True)
        return
    oof = np.full(len(y), np.nan)
    for r in res:
        oof[r["va_idx"]] = r["oof"]
    test = np.mean([r["test"] for r in res], axis=0)
    auc = roc_auc_score(y, oof)
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/oof_{name}.npy", oof)
    np.save(f"{out}/test_{name}.npy", test)
    with open(f"{out}/{name}.json", "w") as f:
        json.dump({"member": member, "cfg": c, "cv_auc": auc,
                   "fold_auc": [float(roc_auc_score(y[r["va_idx"]], r["oof"])) for r in res],
                   "log": [r["log"] for r in res]}, f, indent=1, default=float)
    print(f"{name}: CV AUC {auc:.5f}")
