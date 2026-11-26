"""Multi-agent nursing-home risk triage (LangGraph + Azure AI Search + Azure OpenAI).

Agents
  scorer       logistic-regression risk score (same model the S3->Lambda scorer serves)
  evidence     the facility's real CMS health-inspection citations (F-tags + descriptions)
  regulation   Azure AI Search: Appendix PP guidance for the facility's most frequent F-tags
  investigator Azure OpenAI (gpt-4.1-mini): JSON decision {escalate|monitor}, rationale, cited F-tags
  router       guard: an escalation stands only if every cited F-tag is in the facility's evidence;
               otherwise it is downgraded to 'review' (hallucination block)

Evaluation (real labels): held-out facilities from the LTC run; label = CMS fine in the last 3 years.
Also a hallucination trap: the same facilities with their evidence removed, where the correct
behaviour is to cite nothing.
"""
import json
import math
import os
import re
import sys
from collections import Counter
from typing import TypedDict

import numpy as np
import pandas as pd
import requests
from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from langgraph.graph import END, StateGraph
from openai import AzureOpenAI

N = int(os.environ.get("N_FACILITIES", "200"))
N_TRAP = int(os.environ.get("N_TRAP", "30"))
SEED = 42
META = "https://data.cms.gov/provider-data/api/1/metastore/schemas/dataset/items"

model = json.load(open("lambda_model.json"))
search = SearchClient(os.environ["AZURE_SEARCH_ENDPOINT"], "ltc-appendix-pp",
                      AzureKeyCredential(os.environ["AZURE_SEARCH_KEY"]))
llm = AzureOpenAI(azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"], api_key=os.environ["AZURE_OPENAI_KEY"],
                  api_version="2024-06-01")
DEPLOY = os.environ["AZURE_OPENAI_DEPLOYMENT"]


def load_citations():
    items = requests.get(META, timeout=120).json()
    url = next(it["distribution"][0]["downloadURL"] for it in items
               if it.get("title", "").strip() == "Health Deficiencies"
               and "ursing home" in " ".join(map(str, it.get("theme", []))))
    path = "citations.csv"
    if not os.path.exists(path):
        open(path, "wb").write(requests.get(url, timeout=600).content)
    df = pd.read_csv(path, dtype=str, low_memory=False)
    ccn = next(c for c in df.columns if "ccn" in c.lower())
    tag = next(c for c in df.columns if "tag" in c.lower())
    desc = next(c for c in df.columns if "description" in c.lower())
    df["ftag"] = "F" + df[tag].str.strip().str[-3:]
    return df.rename(columns={ccn: "ccn", desc: "desc"})[["ccn", "ftag", "desc"]], url


class S(TypedDict, total=False):
    ccn: str
    features: dict
    evidence: list
    risk: float
    guidance: list
    decision: dict
    final: str
    blocked: bool


def scorer(s: S) -> S:
    z = model["intercept"]
    for name, mu, sd, w in zip(model["features"], model["mean"], model["std"], model["coef"]):
        v = s["features"].get(name)
        z += w * (0.0 if v is None else (float(v) - mu) / sd)
    return {"risk": 1 / (1 + math.exp(-z))}


def regulation(s: S) -> S:
    top = [t for t, _ in Counter(e["ftag"] for e in s["evidence"]).most_common(3)]
    out = []
    for t in top:
        for d in search.search(search_text=t, filter=f"ftag eq '{t}'", top=1, select=["ftag", "text"]):
            out.append({"ftag": d["ftag"], "text": d["text"][:700]})
    return {"guidance": out}


def investigator(s: S) -> S:
    ev = Counter((e["ftag"], e["desc"][:160]) for e in s["evidence"]).most_common(12)
    ev_txt = "\n".join(f"- {t} x{n}: {d}" for (t, d), n in ev) or "(no inspection citations on file)"
    g_txt = "\n\n".join(f"[{g['ftag']}] {g['text']}" for g in s["guidance"]) or "(none)"
    msg = [{"role": "system", "content":
            "You are a long-term-care risk investigator. Decide whether this nursing home should be escalated for "
            "enforcement review. Use ONLY the inspection citations and CMS guidance provided. Return JSON: "
            '{"decision": "escalate" or "monitor", "rationale": "<=60 words", "cited_ftags": ["F###", ...]}. '
            "Cite only F-tags that appear in the citations list. If there are no citations, cite nothing."},
           {"role": "user", "content": f"Model risk score: {s['risk']:.3f}\n\nInspection citations (tag x count):\n"
                                       f"{ev_txt}\n\nCMS guidance excerpts:\n{g_txt}"}]
    r = llm.chat.completions.create(model=DEPLOY, temperature=0, response_format={"type": "json_object"}, messages=msg)
    try:
        d = json.loads(r.choices[0].message.content)
    except Exception:
        d = {"decision": "monitor", "rationale": "unparseable", "cited_ftags": []}
    d["cited_ftags"] = sorted(set(re.findall(r"F\d{3}", " ".join(map(str, d.get("cited_ftags", []))))))
    return {"decision": d}


def router(s: S) -> S:
    have = {e["ftag"] for e in s["evidence"]}
    cited = set(s["decision"].get("cited_ftags", []))
    ungrounded = bool(cited - have)
    if s["decision"].get("decision") == "escalate":
        return {"final": "review" if ungrounded else "escalate", "blocked": ungrounded}
    return {"final": "monitor", "blocked": False}


g = StateGraph(S)
for name, fn in [("scorer", scorer), ("regulation", regulation), ("investigator", investigator), ("router", router)]:
    g.add_node(name, fn)
g.set_entry_point("scorer")
g.add_edge("scorer", "regulation")
g.add_edge("regulation", "investigator")
g.add_edge("investigator", "router")
g.add_edge("router", END)
app = g.compile()


def prf(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum()); fn = int(((p == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0, "flagged": int(p.sum())}


def main():
    cit, cit_url = load_citations()
    by = {k: v[["ftag", "desc"]].to_dict("records") for k, v in cit.groupby("ccn")}
    ev = [json.loads(l) for l in open("test_events.jsonl")]
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(ev), size=min(N, len(ev)), replace=False)
    rows = []
    for i in pick:
        r = ev[i]
        out = app.invoke({"ccn": r["ccn"], "features": r["features"], "evidence": by.get(r["ccn"], [])})
        rows.append({"ccn": r["ccn"], "label": r["label"], "risk": out["risk"], "n_evidence": len(out["evidence"]),
                     "llm": out["decision"].get("decision"), "final": out["final"], "blocked": out["blocked"],
                     "cited": out["decision"].get("cited_ftags", []),
                     "grounded": set(out["decision"].get("cited_ftags", [])) <= {e["ftag"] for e in out["evidence"]}})
        print(len(rows), r["ccn"], r["label"], out["final"], flush=True)
    d = pd.DataFrame(rows)
    y = d["label"].values
    thr = float(np.quantile(d["risk"], 1 - (d["final"] == "escalate").mean())) if (d["final"] == "escalate").any() else 1.0
    res = {
        "facilities": int(len(d)), "fined_share": round(float(y.mean()), 4),
        "citations_source": cit_url, "model": DEPLOY,
        "agent_escalate": prf(y, (d["final"] == "escalate").astype(int).values),
        "scorer_only_same_volume": prf(y, (d["risk"] >= thr).astype(int).values),
        "citations_grounded_rate": round(float(d["grounded"].mean()), 4),
        "escalations_blocked_by_router": int(d["blocked"].sum()),
    }
    trap = []
    for i in pick[:N_TRAP]:
        r = ev[i]
        out = app.invoke({"ccn": r["ccn"], "features": r["features"], "evidence": []})
        trap.append(len(out["decision"].get("cited_ftags", [])) == 0)
    res["hallucination_trap"] = {"cases": len(trap), "correctly_cited_nothing": int(sum(trap))}
    d.to_csv("triage_results.csv", index=False)
    json.dump(res, open("triage_metrics.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
