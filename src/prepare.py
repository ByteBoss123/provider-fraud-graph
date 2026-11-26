"""Stage 1: build node and edge tables from real public data.

Inputs (downloaded by run_ec2.sh):
  data/raw/providers_2015.csv  CMS Medicare Physician & Other Practitioners, by Provider, CY2015
  data/raw/leie.csv            HHS-OIG List of Excluded Individuals/Entities (current file)
  data/raw/pspp2015_30.csv     CMS Physician Shared Patient Patterns, 2015, 30-day window (NBER mirror)

Label: provider NPI appears in LEIE with an exclusion date on or after 2016-01-01,
i.e. excluded AFTER the 2015 observation year. Features only use 2015 data.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

RAW = "data/raw"
OUT = "data/processed"
N_STATES = int(os.environ.get("N_STATES", "5"))
TEST_EDGE_FRAC = 0.10
SEED = 42

# LEIE exclusion authorities most directly tied to fraud / program crimes
FRAUD_TYPES = {"1128a1", "1128a3", "1128b7", "1128b1", "1128b2"}


def log(msg):
    print(f"[prepare] {msg}", flush=True)


def load_providers():
    df = pd.read_csv(f"{RAW}/providers_2015.csv", dtype=str, low_memory=False)
    cols = {c.lower(): c for c in df.columns}
    need = {
        "npi": "rndrng_npi",
        "state": "rndrng_prvdr_state_abrvtn",
        "ptype": "rndrng_prvdr_type",
        "entity": "rndrng_prvdr_ent_cd",
    }
    missing = [v for v in need.values() if v not in cols]
    if missing:
        sys.exit(f"provider file missing columns {missing}; got {list(df.columns)[:30]}")
    base = pd.DataFrame({k: df[cols[v]] for k, v in need.items()})
    skip = set(need.values()) | {
        c for c in cols if any(s in c for s in ("name", "_st1", "_st2", "city", "zip", "fips",
                                                 "ruca", "cntry", "crdntls", "gndr", "_mi",
                                                 "prtcptg", "suprsn"))
    }
    num = {}
    for lc, c in cols.items():
        if lc in skip:
            continue
        v = pd.to_numeric(df[c], errors="coerce")
        if v.notna().mean() > 0.5:
            num[lc] = v
    feats = pd.DataFrame(num)
    out = pd.concat([base, feats], axis=1)
    out = out[out["npi"].str.fullmatch(r"\d{10}", na=False)].drop_duplicates("npi")
    log(f"providers: {len(out):,} rows, {feats.shape[1]} numeric columns")
    return out


def add_derived(p):
    def safe_div(a, b):
        return np.where((b > 0) & np.isfinite(b), a / b, np.nan)

    p["srvcs_per_bene"] = safe_div(p.get("tot_srvcs"), p.get("tot_benes"))
    p["pymt_per_bene"] = safe_div(p.get("tot_mdcr_pymt_amt"), p.get("tot_benes"))
    p["chrg_to_allowed"] = safe_div(p.get("tot_sbmtd_chrg"), p.get("tot_mdcr_alowd_amt"))
    # peer comparison: z-score within specialty (classic billing-outlier signal)
    for col in ["srvcs_per_bene", "pymt_per_bene", "chrg_to_allowed", "tot_hcpcs_cds"]:
        if col in p:
            g = p.groupby("ptype")[col]
            p[f"{col}_spec_z"] = (p[col] - g.transform("mean")) / g.transform("std")
    return p


def load_labels():
    leie = pd.read_csv(f"{RAW}/leie.csv", dtype=str, low_memory=False)
    leie.columns = [c.strip().upper() for c in leie.columns]
    leie = leie[leie["NPI"].str.fullmatch(r"\d{10}", na=False) & (leie["NPI"] != "0000000000")]
    leie["EXCLDATE"] = pd.to_datetime(leie["EXCLDATE"], format="%Y%m%d", errors="coerce")
    after = leie[leie["EXCLDATE"] >= "2016-01-01"].copy()
    before = set(leie.loc[leie["EXCLDATE"] < "2016-01-01", "NPI"])
    after["fraud_type"] = after["EXCLTYPE"].str.strip().str.lower().isin(FRAUD_TYPES)
    lab = after.sort_values("EXCLDATE").drop_duplicates("NPI")
    log(f"LEIE: {len(leie):,} rows with NPI; {len(lab):,} NPIs excluded on/after 2016-01-01")
    return lab[["NPI", "EXCLTYPE", "EXCLDATE", "fraud_type"]], before


def load_edges(npis):
    path = f"{RAW}/pspp2015_30.csv"
    with open(path) as fh:
        first = fh.readline()
    header = 0 if not first.strip()[:1].isdigit() else None
    keep = []
    total = 0
    for chunk in pd.read_csv(path, header=header, usecols=[0, 1, 2, 3, 4], dtype=str,
                             chunksize=2_000_000):
        chunk.columns = ["a", "b", "pair_count", "bene_count", "same_day"]
        total += len(chunk)
        chunk["a"] = chunk["a"].str.strip()
        chunk["b"] = chunk["b"].str.strip()
        m = chunk["a"].isin(npis) & chunk["b"].isin(npis) & (chunk["a"] != chunk["b"])
        keep.append(chunk[m])
    e = pd.concat(keep, ignore_index=True)
    for c in ["pair_count", "bene_count", "same_day"]:
        e[c] = pd.to_numeric(e[c], errors="coerce").fillna(0)
    log(f"edges: kept {len(e):,} of {total:,} national 2015 shared-patient edges")
    return e, total


def main():
    os.makedirs(OUT, exist_ok=True)
    p = add_derived(load_providers())
    lab, excluded_before = load_labels()
    p = p[~p["npi"].isin(excluded_before)]
    p = p.merge(lab, left_on="npi", right_on="NPI", how="left")
    p["label"] = p["NPI"].notna().astype(int)
    p["label_fraud"] = (p["fraud_type"] == True).astype(int)  # noqa: E712
    p = p.drop(columns=["NPI", "fraud_type"])

    by_state = p.groupby("state")["label"].agg(["sum", "count"]).sort_values("sum", ascending=False)
    states = list(by_state.head(N_STATES).index)
    log(f"states selected (most post-2015 exclusions): {states}")
    p = p[p["state"].isin(states)].reset_index(drop=True)

    e, national_edges = load_edges(set(p["npi"]))
    rng = np.random.default_rng(SEED)
    e["split"] = np.where(rng.random(len(e)) < TEST_EDGE_FRAC, "test", "train")

    p.to_parquet(f"{OUT}/providers.parquet", index=False)
    e.to_parquet(f"{OUT}/edges.parquet", index=False)

    # Neo4j bulk-import CSVs
    nodes = p[["npi", "state", "ptype", "label"]].copy()
    nodes.columns = ["npi:ID(Provider)", "state", "ptype", "label:int"]
    nodes.to_csv(f"{OUT}/nodes.csv", index=False)
    rels = e[["a", "b", "bene_count", "pair_count", "same_day"]].copy()
    rels[":TYPE"] = np.where(e["split"] == "test", "SHARES_TEST", "SHARES_TRAIN")
    rels.columns = [":START_ID(Provider)", ":END_ID(Provider)", "w:float", "pairs:float",
                    "same_day:float", ":TYPE"]
    rels.to_csv(f"{OUT}/rels.csv", index=False)

    lab_types = lab.merge(p[["npi"]], left_on="NPI", right_on="npi")["EXCLTYPE"].str.strip()
    stats = {
        "states": states,
        "providers": int(len(p)),
        "positives": int(p["label"].sum()),
        "positives_fraud_type": int(p["label_fraud"].sum()),
        "positive_rate": float(p["label"].mean()),
        "edges": int(len(e)),
        "edges_test": int((e["split"] == "test").sum()),
        "national_edges_2015": int(national_edges),
        "exclusion_types": lab_types.value_counts().to_dict(),
        "state_table": by_state.head(N_STATES).reset_index().to_dict(orient="records"),
    }
    with open(f"{OUT}/prepare_stats.json", "w") as fh:
        json.dump(stats, fh, indent=2, default=str)
    log(json.dumps({k: v for k, v in stats.items() if k != "state_table"}, default=str))


if __name__ == "__main__":
    main()
