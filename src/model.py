"""Stage 3: models, link prediction, MLflow tracking, Tableau extracts.

Leakage rules:
- nodes split 70/30 (stratified) BEFORE any label-derived graph feature is built;
- label-derived features (neighbor exclusion share, community exclusion rate, vector-kNN hits)
  use TRAIN labels only, leave-one-out for train nodes;
- GDS embeddings/centralities are unsupervised and built on training edges only.
No NPI or provider name is written to outputs/ (aggregates and hashed rows only).
"""
import hashlib
import json
import os

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split

import graph

P = "data/processed"
OUT = "outputs"
SEED = 42
rng = np.random.default_rng(SEED)


def log(msg):
    print(f"[model] {msg}", flush=True)


def metrics(y, s):
    order = np.argsort(-s)
    k1 = max(1, int(0.01 * len(y)))
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "precision_at_100": float(y[order[:100]].mean()),
        "recall_top1pct": float(y[order[:k1]].sum() / max(1, y.sum())),
        "lift_top1pct": float(y[order[:k1]].mean() / max(1e-9, y.mean())),
        "base_rate": float(y.mean()),
        "n_test": int(len(y)),
        "n_pos_test": int(y.sum()),
    }


def label_features(df, edges, train_mask):
    y_tr = np.where(train_mask, df["label"].values, np.nan)
    lab = pd.Series(y_tr, index=df["npi"])
    tr = edges[edges["split"] == "train"]
    und = pd.concat([tr[["a", "b", "bene_count"]],
                     tr[["b", "a", "bene_count"]].rename(columns={"b": "a", "a": "b"})])
    und["nb_lab"] = und["b"].map(lab)
    und = und[und["nb_lab"].notna()]
    und["wy"] = und["bene_count"] * und["nb_lab"]
    agg = und.groupby("a").agg(wy=("wy", "sum"), w=("bene_count", "sum"), n_pos_nb=("nb_lab", "sum"))
    df["nbr_excl_share"] = df["npi"].map(agg["wy"] / agg["w"]).fillna(0)
    df["nbr_excl_count"] = df["npi"].map(agg["n_pos_nb"]).fillna(0)

    # community exclusion rate, leave-one-out for train nodes
    g = pd.DataFrame({"c": df["community"], "y": y_tr})
    s = g.groupby("c")["y"].transform("sum")
    n = g.groupby("c")["y"].transform("count")
    own = g["y"].fillna(0)
    own_n = g["y"].notna().astype(int)
    df["comm_excl_rate"] = ((s - own) / (n - own_n).replace(0, np.nan)).fillna(0)
    df["comm_size"] = df.groupby("community")["npi"].transform("count")

    # vector index: nearest neighbours (cosine on FastRP) of each TRAIN positive
    pos_ids = df.loc[train_mask & (df["label"] == 1) & (df["degree"] > 0), "npi"].tolist()
    kn = graph.knn(pos_ids, k=51)
    hits = kn.groupby("neighbor_npi").size()
    df["knn_pos_hits"] = df["npi"].map(hits).fillna(0)
    log(f"vector-index kNN: {len(pos_ids)} train positives queried, {len(kn):,} neighbour rows")
    return df


def link_prediction(df, edges):
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    E = df.set_index("npi")[emb_cols]
    deg = df.set_index("npi")["degree"]
    key = lambda a, b: np.where(a < b, a + b, b + a)  # noqa: E731
    edges = edges.copy()
    edges["k"] = key(edges["a"].values, edges["b"].values)
    train_keys = set(edges.loc[edges["split"] == "train", "k"])
    test = edges[(edges["split"] == "test") & ~edges["k"].isin(train_keys)].drop_duplicates("k")
    train = edges[edges["split"] == "train"].drop_duplicates("k")
    all_keys = set(edges["k"])
    npis = df.loc[df["degree"] > 0, "npi"].values

    def negatives(n):
        a = rng.choice(npis, n * 2)
        b = rng.choice(npis, n * 2)
        k = key(a, b)
        m = (a != b) & ~pd.Series(k).isin(all_keys).values
        return a[m][:n], b[m][:n]

    def feats(a, b):
        return E.loc[a].values * E.loc[b].values

    n_tr = min(200_000, len(train))
    n_te = min(200_000, len(test))
    tr = train.sample(n_tr, random_state=SEED)
    te = test.sample(n_te, random_state=SEED)
    na, nb = negatives(n_tr + n_te)
    Xtr = np.vstack([feats(tr["a"], tr["b"]), feats(na[:n_tr], nb[:n_tr])])
    ytr = np.r_[np.ones(n_tr), np.zeros(n_tr)]
    Xte = np.vstack([feats(te["a"], te["b"]), feats(na[n_tr:], nb[n_tr:])])
    yte = np.r_[np.ones(n_te), np.zeros(len(na) - n_tr)]
    lr = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    s = lr.predict_proba(Xte)[:, 1]
    pa = np.log1p(np.r_[deg.loc[te["a"]].values * deg.loc[te["b"]].values,
                        deg.loc[na[n_tr:]].values * deg.loc[nb[n_tr:]].values])
    res = {
        "fastrp_hadamard_lr": {"roc_auc": float(roc_auc_score(yte, s)),
                               "ap": float(average_precision_score(yte, s))},
        "preferential_attachment": {"roc_auc": float(roc_auc_score(yte, pa)),
                                    "ap": float(average_precision_score(yte, pa))},
        "n_test_pos": int(n_te), "n_test_neg": int(len(yte) - n_te),
        "note": "held-out edges never seen by GDS; negatives are random non-adjacent pairs",
    }
    log(f"link prediction: {res}")
    return res


def main():
    os.makedirs(OUT, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("provider-fraud-graph")

    prov = pd.read_parquet(f"{P}/providers.parquet")
    gnodes = pd.read_parquet(f"{P}/graph_nodes.parquet")
    edges = pd.read_parquet(f"{P}/edges.parquet")
    df = prov.merge(gnodes, on="npi", how="left")
    for c in ["pagerank", "degree", "wdegree", "clustering"]:
        df[c] = df[c].fillna(0)
    df["community"] = df["community"].fillna(-1)

    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.3, random_state=SEED,
                                      stratify=df["label"])
    train_mask = np.zeros(len(df), bool)
    train_mask[idx_tr] = True
    df = label_features(df, edges, train_mask)

    drop = {"npi", "label", "label_fraud", "EXCLTYPE", "EXCLDATE", "community", "entity"}
    billing = [c for c in prov.columns if c not in drop and c not in ("state", "ptype")]
    structural = ["pagerank", "degree", "wdegree", "clustering", "comm_size"] + \
                 [c for c in df.columns if c.startswith("emb_")]
    labelgraph = ["nbr_excl_share", "nbr_excl_count", "comm_excl_rate", "knn_pos_hits"]
    for c in ["state", "ptype"]:
        df[c] = df[c].astype("category")
    cat = ["state", "ptype"]

    y = df["label"].values
    sets = {
        "xgb_billing": billing + cat,
        "xgb_billing_structural": billing + cat + structural,
        "xgb_full_graph": billing + cat + structural + labelgraph,
    }
    results, scores = {}, {}

    Xb = df[billing].replace([np.inf, -np.inf], np.nan)
    iso = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1)
    iso.fit(Xb.iloc[idx_tr].fillna(Xb.median()))
    s = -iso.score_samples(Xb.iloc[idx_te].fillna(Xb.median()))
    results["isolation_forest_billing"] = metrics(y[idx_te], s)
    scores["isolation_forest_billing"] = s
    with mlflow.start_run(run_name="isolation_forest_billing"):
        mlflow.log_params({"n_estimators": 300, "features": len(billing)})
        mlflow.log_metrics(results["isolation_forest_billing"])

    in_tr, in_val = train_test_split(idx_tr, test_size=0.2, random_state=SEED, stratify=y[idx_tr])
    spw = float((y[idx_tr] == 0).sum() / max(1, y[idx_tr].sum()))
    params = dict(n_estimators=2000, learning_rate=0.03, max_depth=5, subsample=0.8,
                  colsample_bytree=0.6, min_child_weight=5, scale_pos_weight=spw,
                  tree_method="hist", enable_categorical=True, eval_metric="aucpr",
                  early_stopping_rounds=100, random_state=SEED, n_jobs=-1)
    models = {}
    for name, cols in sets.items():
        X = df[cols].replace([np.inf, -np.inf], np.nan)
        m = xgb.XGBClassifier(**params)
        m.fit(X.iloc[in_tr], y[in_tr], eval_set=[(X.iloc[in_val], y[in_val])], verbose=False)
        s = m.predict_proba(X.iloc[idx_te])[:, 1]
        results[name] = metrics(y[idx_te], s)
        results[name]["best_iteration"] = int(m.best_iteration)
        results[name]["n_features"] = len(cols)
        scores[name] = s
        models[name] = (m, cols)
        with mlflow.start_run(run_name=name):
            mlflow.log_params({k: v for k, v in params.items() if k != "eval_metric"})
            mlflow.log_param("n_features", len(cols))
            mlflow.log_metrics({k: v for k, v in results[name].items() if isinstance(v, (int, float))})
        log(f"{name}: {results[name]}")

    # same best model, scored against the fraud-authority-only label subset
    yf = df["label_fraud"].values[idx_te]
    results["xgb_full_graph_on_fraud_type_label"] = metrics(yf, scores["xgb_full_graph"])

    # bootstrap PR-AUC difference: full graph vs billing-only
    yt = y[idx_te]
    diffs = []
    for _ in range(500):
        b = rng.integers(0, len(yt), len(yt))
        if yt[b].sum() == 0:
            continue
        diffs.append(average_precision_score(yt[b], scores["xgb_full_graph"][b]) -
                     average_precision_score(yt[b], scores["xgb_billing"][b]))
    results["bootstrap_prauc_diff_full_vs_billing"] = {
        "mean": float(np.mean(diffs)), "ci95": [float(np.percentile(diffs, 2.5)),
                                                float(np.percentile(diffs, 97.5))]}
    diffs = []
    for _ in range(500):
        b = rng.integers(0, len(yt), len(yt))
        if yt[b].sum() == 0:
            continue
        diffs.append(average_precision_score(yt[b], scores["xgb_billing_structural"][b]) -
                     average_precision_score(yt[b], scores["xgb_billing"][b]))
    results["bootstrap_prauc_diff_structural_vs_billing"] = {
        "mean": float(np.mean(diffs)), "ci95": [float(np.percentile(diffs, 2.5)),
                                                float(np.percentile(diffs, 97.5))]}

    results["link_prediction"] = link_prediction(df, edges)

    # ---------- Tableau extracts (no NPIs) ----------
    m, cols = models["xgb_full_graph"]
    imp = pd.Series(m.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    imp.head(25).rename_axis("feature").reset_index(name="gain").to_csv(
        f"{OUT}/feature_importance.csv", index=False)

    pr_rows = []
    for name, s in scores.items():
        pr, rc, _ = precision_recall_curve(yt, s)
        keep = np.unique(np.linspace(0, len(pr) - 1, 300).astype(int))
        pr_rows += [{"model": name, "recall": float(rc[i]), "precision": float(pr[i])} for i in keep]
    pd.DataFrame(pr_rows).to_csv(f"{OUT}/pr_curves.csv", index=False)

    te = df.iloc[idx_te].copy()
    te["score"] = scores["xgb_full_graph"]
    te["score_billing"] = scores["xgb_billing"]
    lift = []
    for col, name in [("score", "xgb_full_graph"), ("score_billing", "xgb_billing")]:
        te["decile"] = pd.qcut(te[col].rank(method="first", ascending=False), 10,
                               labels=list(range(1, 11)))
        d = te.groupby("decile", observed=True).agg(providers=("label", "size"),
                                                    excluded=("label", "sum")).reset_index()
        d["model"] = name
        d["excluded_rate"] = d["excluded"] / d["providers"]
        d["cum_capture"] = d["excluded"].cumsum() / d["excluded"].sum()
        lift.append(d)
    pd.concat(lift).to_csv(f"{OUT}/lift_deciles.csv", index=False)

    comm = df[df["community"] >= 0].groupby("community").agg(
        providers=("npi", "size"), excluded=("label", "sum"),
        top_state=("state", lambda s: s.mode().iat[0]),
        top_specialty=("ptype", lambda s: s.mode().iat[0]),
        mean_wdegree=("wdegree", "mean")).reset_index()
    comm = comm[comm["providers"] >= 20]
    comm["excluded_rate"] = comm["excluded"] / comm["providers"]
    comm["rate_vs_base"] = comm["excluded_rate"] / df["label"].mean()
    comm.sort_values("excluded_rate", ascending=False).to_csv(f"{OUT}/communities.csv", index=False)

    spec = te.groupby("ptype", observed=True).agg(
        test_providers=("label", "size"), excluded=("label", "sum"),
        mean_risk=("score", "mean")).reset_index()
    spec = spec[spec["test_providers"] >= 50].sort_values("mean_risk", ascending=False)
    spec.to_csv(f"{OUT}/specialty_risk.csv", index=False)

    st = te.groupby("state", observed=True).agg(test_providers=("label", "size"),
                                                excluded=("label", "sum"),
                                                mean_risk=("score", "mean")).reset_index()
    st.to_csv(f"{OUT}/state_risk.csv", index=False)

    te["provider_hash"] = te["npi"].map(lambda v: hashlib.sha256(v.encode()).hexdigest()[:12])
    te[["provider_hash", "state", "ptype", "label", "score", "score_billing", "degree",
        "comm_excl_rate", "nbr_excl_share"]].to_parquet(f"{P}/test_scores_hashed.parquet", index=False)

    with open(f"{OUT}/metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)
    log("done")


if __name__ == "__main__":
    main()
