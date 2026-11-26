"""Long-Term Care extension: nursing-home ownership graph and penalty-risk model.

Real CMS Care Compare (Provider Data Catalog) nursing-home files, resolved at run time:
  Provider Information  - one row per certified nursing home (staffing, quality, beds, ownership type)
  Ownership             - owners/managers per facility (individuals and organizations)
  Penalties             - civil money penalties (fines) and payment denials, last 3 years

Graph: (:Facility)-[:OWNED_BY]->(:Owner) in Neo4j; GDS WCC finds ownership networks,
Louvain finds communities on the facility-owner graph; Cypher computes co-owned-facility
fine rates using TRAINING labels only.

Label: facility received at least one fine in the Penalties file. This is a cross-sectional
association (current staffing/quality vs. last-3-year fines), not a forward prediction.
Features exclude every inspection, citation, complaint, incident, abuse and penalty field.
"""
import json
import os
import re
import time

import mlflow
import numpy as np
import pandas as pd
import requests
import xgboost as xgb
from neo4j import GraphDatabase
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

OUT = "ltc_outputs"
RAW = "ltc_raw"
SEED = 42
URI, AUTH = "bolt://localhost:7687", ("neo4j", "fraudgraph123")
META = "https://data.cms.gov/provider-data/api/1/metastore/schemas/dataset/items"
EXCLUDE = ("fine", "penalt", "denial", "deficien", "inspection", "overall rating", "citation",
           "complaint", "incident", "abuse", "special focus", "rating cycle", "latitude", "longitude",
           "zip", "phone", "fips", "ccn", "survey", "processing", "county")


def log(m):
    print(f"[ltc] {m}", flush=True)


def resolve_downloads():
    items = requests.get(META, timeout=120).json()
    want = {"provider": "Provider Information", "ownership": "Ownership", "penalties": "Penalties"}
    found = {}
    for it in items:
        themes = " ".join(t if isinstance(t, str) else str(t) for t in it.get("theme", []))
        if "ursing home" not in themes:
            continue
        for k, title in want.items():
            if it.get("title", "").strip() == title:
                found[k] = (it["identifier"], it["distribution"][0]["downloadURL"])
    log(f"resolved: {found}")
    missing = set(want) - set(found)
    if missing:
        raise SystemExit(f"could not resolve {missing}")
    return found


def col(df, *keys):
    for c in df.columns:
        lc = c.lower()
        if all(k in lc for k in keys):
            return c
    raise KeyError(f"no column with {keys}: {list(df.columns)[:40]}")


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(RAW, exist_ok=True)
    src = resolve_downloads()
    frames = {}
    for k, (ident, url) in src.items():
        path = f"{RAW}/{k}.csv"
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        open(path, "wb").write(r.content)
        frames[k] = pd.read_csv(path, dtype=str, low_memory=False, encoding_errors="replace")
        log(f"{k}: {len(frames[k]):,} rows from {url}")
    prov, own, pen = frames["provider"], frames["ownership"], frames["penalties"]

    ccn_p, ccn_o, ccn_x = col(prov, "ccn"), col(own, "ccn"), col(pen, "ccn")
    ptype = col(pen, "penalty type")
    fined = set(pen.loc[pen[ptype].str.strip().str.lower() == "fine", ccn_x].str.strip())

    df = pd.DataFrame({"ccn": prov[ccn_p].str.strip(), "state": prov[col(prov, "state")],
                       "ownership_type": prov[col(prov, "ownership type")]})
    feats = []
    for c in prov.columns:
        lc = c.lower()
        if any(e in lc for e in EXCLUDE) or c in (ccn_p,):
            continue
        v = pd.to_numeric(prov[c], errors="coerce")
        if v.notna().mean() > 0.6 and v.nunique() > 2:
            name = re.sub(r"[^a-z0-9]+", "_", lc).strip("_")[:60]
            df[name] = v.values
            feats.append(name)
    df["label"] = df["ccn"].isin(fined).astype(int)
    log(f"facilities {len(df):,}; fined {df['label'].sum():,} ({df['label'].mean():.1%}); {len(feats)} features")

    okey = own[col(own, "owner type")].fillna("") + "|" + own[col(own, "owner name")].fillna("").str.upper().str.strip()
    edges = pd.DataFrame({"ccn": own[ccn_o].str.strip(), "owner": okey}).dropna().drop_duplicates()
    edges = edges[edges["ccn"].isin(set(df["ccn"])) & (edges["owner"].str.len() > 3)]
    owners = pd.DataFrame({"owner": edges["owner"].unique()})
    owners["oid"] = ["o" + str(i) for i in range(len(owners))]
    edges = edges.merge(owners, on="owner")
    log(f"ownership edges {len(edges):,}; owners {len(owners):,}")

    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.3, random_state=SEED,
                                      stratify=df["label"])
    df["split"] = "test"
    df.loc[idx_tr, "split"] = "train"

    drv = GraphDatabase.driver(URI, auth=AUTH)
    for _ in range(60):
        try:
            drv.verify_connectivity()
            break
        except Exception:
            time.sleep(5)
    gstats = {}
    with drv.session() as s:
        s.run("MATCH (n) WHERE n:Facility OR n:Owner DETACH DELETE n").consume()
        s.run("CREATE INDEX fac IF NOT EXISTS FOR (f:Facility) ON (f.ccn)").consume()
        s.run("CREATE INDEX own IF NOT EXISTS FOR (o:Owner) ON (o.oid)").consume()
        s.run("CALL db.awaitIndexes(600)").consume()
        rows = df[["ccn", "state", "label", "split"]].to_dict("records")
        for i in range(0, len(rows), 5000):
            s.run("UNWIND $r AS r CREATE (:Facility {ccn: r.ccn, state: r.state, label: r.label, split: r.split})",
                  r=rows[i:i + 5000]).consume()
        orows = owners.to_dict("records")
        for i in range(0, len(orows), 5000):
            s.run("UNWIND $r AS r CREATE (:Owner {oid: r.oid, name: r.owner})", r=orows[i:i + 5000]).consume()
        erows = edges[["ccn", "oid"]].to_dict("records")
        for i in range(0, len(erows), 5000):
            s.run("UNWIND $r AS r MATCH (f:Facility {ccn: r.ccn}) MATCH (o:Owner {oid: r.oid}) "
                  "CREATE (f)-[:OWNED_BY]->(o)", r=erows[i:i + 5000]).consume()
        s.run("CALL gds.graph.drop('own', false) YIELD graphName RETURN graphName").consume()
        gstats["projection"] = s.run("CALL gds.graph.project('own', ['Facility','Owner'], "
                                     "{OWNED_BY: {orientation: 'UNDIRECTED'}}) "
                                     "YIELD nodeCount, relationshipCount RETURN nodeCount, relationshipCount").data()[0]
        gstats["wcc"] = s.run("CALL gds.wcc.write('own', {writeProperty: 'network'}) "
                              "YIELD componentCount RETURN componentCount").data()[0]
        gstats["louvain"] = s.run("CALL gds.louvain.write('own', {writeProperty: 'community', concurrency: 1}) "
                                  "YIELD communityCount, modularity RETURN communityCount, modularity").data()[0]
        # co-owned facilities: fine rate among TRAIN facilities sharing at least one owner
        co = s.run("""
            MATCH (f:Facility)
            OPTIONAL MATCH (f)-[:OWNED_BY]->(:Owner)<-[:OWNED_BY]-(g:Facility)
            WHERE g <> f AND g.split = 'train'
            WITH f, collect(DISTINCT g) AS peers
            RETURN f.ccn AS ccn, f.network AS network, f.community AS community, size(peers) AS co_owned_train,
                   CASE WHEN size(peers) = 0 THEN null
                        ELSE toFloat(reduce(t = 0, p IN peers | t + p.label)) / size(peers) END AS co_owned_fine_rate,
                   COUNT { (f)-[:OWNED_BY]->() } AS n_owners""").data()
        gstats["co_owned_query_rows"] = len(co)
    drv.close()
    co = pd.DataFrame(co)
    df = df.merge(co, on="ccn", how="left")
    df["network_size"] = df.groupby("network")["ccn"].transform("count")
    df["has_co_owned"] = df["co_owned_fine_rate"].notna().astype(int)
    df["co_owned_fine_rate"] = df["co_owned_fine_rate"].fillna(-1)

    graph_feats = ["network_size", "n_owners", "co_owned_train", "co_owned_fine_rate", "has_co_owned"]
    for c in ["state", "ownership_type"]:
        df[c] = df[c].astype("category")
    y = df["label"].values
    in_tr, in_val = train_test_split(idx_tr, test_size=0.2, random_state=SEED, stratify=y[idx_tr])

    mlflow.set_tracking_uri("sqlite:///ltc_mlflow.db")
    mlflow.set_experiment("ltc-ownership-graph")
    res = {"facilities": int(len(df)), "fined": int(y.sum()), "base_rate": float(y.mean()),
           "owners": int(len(owners)), "ownership_edges": int(len(edges)), "graph": gstats}
    scores = {}
    for name, cols in {"xgb_facility_only": feats + ["state", "ownership_type"],
                       "xgb_facility_plus_ownership_graph": feats + ["state", "ownership_type"] + graph_feats}.items():
        m = xgb.XGBClassifier(n_estimators=1500, learning_rate=0.03, max_depth=5, subsample=0.8,
                              colsample_bytree=0.7, tree_method="hist", enable_categorical=True,
                              eval_metric="aucpr", early_stopping_rounds=100, random_state=SEED, n_jobs=-1)
        m.fit(df[cols].iloc[in_tr], y[in_tr], eval_set=[(df[cols].iloc[in_val], y[in_val])], verbose=False)
        s_ = m.predict_proba(df[cols].iloc[idx_te])[:, 1]
        scores[name] = s_
        res[name] = {"roc_auc": float(roc_auc_score(y[idx_te], s_)),
                     "pr_auc": float(average_precision_score(y[idx_te], s_)),
                     "best_iteration": int(m.best_iteration), "n_features": len(cols)}
        with mlflow.start_run(run_name=name):
            mlflow.log_param("n_features", len(cols))
            mlflow.log_metrics({k: v for k, v in res[name].items()})
        log(f"{name}: {res[name]}")
    rng = np.random.default_rng(SEED)
    yt = y[idx_te]
    d = []
    for _ in range(1000):
        b = rng.integers(0, len(yt), len(yt))
        d.append(roc_auc_score(yt[b], scores["xgb_facility_plus_ownership_graph"][b]) -
                 roc_auc_score(yt[b], scores["xgb_facility_only"][b]))
    res["bootstrap_rocauc_gain_graph"] = {"mean": float(np.mean(d)),
                                          "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}

    # fine rate by ownership-network size (descriptive, all labels)
    bins = pd.cut(df["network_size"], [0, 1, 5, 20, 100, 10_000], labels=["1", "2-5", "6-20", "21-100", "100+"])
    tab = df.groupby(bins, observed=True).agg(facilities=("label", "size"), fined=("label", "sum")).reset_index()
    tab["fine_rate"] = tab["fined"] / tab["facilities"]
    tab.rename(columns={"network_size": "network_size_bin"}).to_csv(f"{OUT}/fine_rate_by_network_size.csv", index=False)
    res["fine_rate_by_network_size"] = tab.astype({"network_size": str}).to_dict(orient="records")

    # logistic-regression scorer for the event-driven Lambda (numeric features only, standardized)
    lr_cols = feats + graph_feats
    X = df[lr_cols].astype(float)
    mu, sd = X.iloc[idx_tr].mean(), X.iloc[idx_tr].std().replace(0, 1)
    Z = ((X - mu) / sd).fillna(0)
    lr = LogisticRegression(max_iter=2000, C=0.5).fit(Z.iloc[idx_tr], y[idx_tr])
    s_lr = lr.predict_proba(Z.iloc[idx_te])[:, 1]
    res["logreg_for_lambda"] = {"roc_auc": float(roc_auc_score(yt, s_lr)),
                                "pr_auc": float(average_precision_score(yt, s_lr))}
    model = {"version": "ltc-lr-v1", "features": lr_cols, "mean": mu.fillna(0).tolist(),
             "std": sd.fillna(1).tolist(), "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}
    json.dump(model, open(f"{OUT}/lambda_model.json", "w"))
    te = df.iloc[idx_te]
    with open(f"{OUT}/test_events.jsonl", "w") as fh:
        for _, r in te.iterrows():
            rec = {"ccn": r["ccn"], "label": int(r["label"]),
                   "features": {c: (None if pd.isna(r[c]) else float(r[c])) for c in lr_cols}}
            fh.write(json.dumps(rec) + "\n")
    out = df.drop(columns=["network", "community"]).copy()
    out.to_csv(f"{OUT}/facility_features.csv", index=False)
    json.dump(res, open(f"{OUT}/ltc_metrics.json", "w"), indent=2, default=str)
    log(json.dumps({k: v for k, v in res.items() if k != "fine_rate_by_network_size"}, default=str))


if __name__ == "__main__":
    main()
