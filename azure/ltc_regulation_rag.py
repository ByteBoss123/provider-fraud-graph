"""LTC surveyor-guidance retrieval on Azure AI Search (+ optional Azure OpenAI answers).

Corpus : CMS State Operations Manual Appendix PP, Guidance to Surveyors for Long Term Care
         Facilities (Rev. 225, 2024), chunked by F-tag.
Queries: real CMS nursing-home Health Deficiencies citations (Care Compare). Each distinct
         citation description is a query; the correct answer is its F-tag's guidance.
Metric : Recall@5 / MRR@10 = did retrieval return a chunk from the cited F-tag.

Usage
  python ltc_regulation_rag.py prepare            # download + chunk + build queries (no Azure needed)
  python ltc_regulation_rag.py local              # local baselines: BM25, MiniLM vectors, hybrid (RRF)
  python ltc_regulation_rag.py azure              # index + query Azure AI Search (keyword, vector, hybrid)
  python ltc_regulation_rag.py answer "question"  # optional: grounded answer with Azure OpenAI

Azure env vars: AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_KEY
Optional:       AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_KEY, AZURE_OPENAI_DEPLOYMENT
"""
import io
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import requests

PDF_URL = "https://www.cms.gov/files/document/r225soma.pdf"
META = "https://data.cms.gov/provider-data/api/1/metastore/schemas/dataset/items"
OUT = "rag_out"
INDEX = "ltc-appendix-pp"
EMB = "sentence-transformers/all-MiniLM-L6-v2"


def prepare():
    from pypdf import PdfReader
    os.makedirs(OUT, exist_ok=True)
    pdf = requests.get(PDF_URL, timeout=300).content
    text = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(pdf)).pages)
    # Appendix PP sections open with an F-tag line such as "F689" (optionally with a revision note)
    parts = re.split(r"\n\s*(F\d{3})\s*(?:\n|\()", text)
    chunks = []
    for i in range(1, len(parts) - 1, 2):
        tag, body = parts[i], parts[i + 1]
        body = re.sub(r"\s+", " ", body).strip()
        for j in range(0, max(len(body), 1), 1500):
            piece = body[j:j + 1800]
            if len(piece) > 200:
                chunks.append({"id": f"{tag}-{j // 1500}", "ftag": tag, "text": piece})
    pd.DataFrame(chunks).to_json(f"{OUT}/chunks.jsonl", orient="records", lines=True)

    items = requests.get(META, timeout=120).json()
    url = next(it["distribution"][0]["downloadURL"] for it in items
               if it.get("title", "").strip() == "Health Deficiencies"
               and "ursing home" in " ".join(map(str, it.get("theme", []))))
    dfc = pd.read_csv(io.BytesIO(requests.get(url, timeout=600).content), dtype=str, low_memory=False)
    tagc = next(c for c in dfc.columns if "tag" in c.lower())
    desc = next(c for c in dfc.columns if "description" in c.lower())
    dfc["ftag"] = "F" + dfc[tagc].str.strip().str[-3:]
    counts = dfc.groupby(["ftag", desc]).size().reset_index(name="citations")
    tags_in_corpus = {c["ftag"] for c in chunks}
    q = counts[counts["ftag"].isin(tags_in_corpus)].rename(columns={desc: "query"})
    q.to_csv(f"{OUT}/queries.csv", index=False)
    stats = {"pdf_url": PDF_URL, "deficiency_url": url, "chunks": len(chunks),
             "ftags_in_corpus": len(tags_in_corpus), "citation_rows": int(len(dfc)),
             "queries": int(len(q)), "queries_citation_weight": int(q["citations"].sum())}
    json.dump(stats, open(f"{OUT}/prepare_stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


def load():
    ch = pd.read_json(f"{OUT}/chunks.jsonl", lines=True)
    q = pd.read_csv(f"{OUT}/queries.csv")
    return ch, q


def evaluate(ranked_tags, q):
    hits5, rr = [], []
    for tags, gold in zip(ranked_tags, q["ftag"]):
        hits5.append(gold in tags[:5])
        r = next((i + 1 for i, t in enumerate(tags[:10]) if t == gold), None)
        rr.append(1 / r if r else 0)
    w = q["citations"].values
    return {"recall_at_5": float(np.mean(hits5)), "mrr_at_10": float(np.mean(rr)),
            "recall_at_5_citation_weighted": float(np.average(hits5, weights=w)), "queries": int(len(q))}


def rrf(*rank_lists, k=60):
    score = {}
    for rl in rank_lists:
        for r, doc in enumerate(rl):
            score[doc] = score.get(doc, 0) + 1 / (k + r + 1)
    return [d for d, _ in sorted(score.items(), key=lambda x: -x[1])]


def local():
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    ch, q = load()
    tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())  # noqa: E731
    bm = BM25Okapi([tok(t) for t in ch["text"]])
    model = SentenceTransformer(EMB)
    E = model.encode(ch["text"].tolist(), normalize_embeddings=True, batch_size=64)
    Q = model.encode(q["query"].tolist(), normalize_embeddings=True, batch_size=64)
    np.save(f"{OUT}/chunk_vectors.npy", E)
    res, ids = {}, ch["id"].tolist()
    tag_of = dict(zip(ch["id"], ch["ftag"]))
    bm_rank = [[ids[i] for i in np.argsort(-bm.get_scores(tok(s)))[:50]] for s in q["query"]]
    vec_rank = [[ids[i] for i in np.argsort(-(E @ v))[:50]] for v in Q]
    for name, ranks in {"bm25": bm_rank, "vector_minilm": vec_rank,
                        "hybrid_rrf": [rrf(a, b) for a, b in zip(bm_rank, vec_rank)]}.items():
        res[name] = evaluate([[tag_of[d] for d in r] for r in ranks], q)
    json.dump(res, open(f"{OUT}/local_metrics.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


def azure():
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient
    from azure.search.documents.indexes import SearchIndexClient
    from azure.search.documents.indexes.models import (HnswAlgorithmConfiguration, SearchField,
                                                       SearchFieldDataType, SearchIndex, SimpleField,
                                                       SearchableField, VectorSearch, VectorSearchProfile)
    from azure.search.documents.models import VectorizedQuery
    from sentence_transformers import SentenceTransformer
    ep, key = os.environ["AZURE_SEARCH_ENDPOINT"], os.environ["AZURE_SEARCH_KEY"]
    cred = AzureKeyCredential(key)
    ch, q = load()
    model = SentenceTransformer(EMB)
    E = np.load(f"{OUT}/chunk_vectors.npy") if os.path.exists(f"{OUT}/chunk_vectors.npy") else \
        model.encode(ch["text"].tolist(), normalize_embeddings=True, batch_size=64)
    ic = SearchIndexClient(ep, cred)
    fields = [SimpleField(name="id", type=SearchFieldDataType.String, key=True),
              SimpleField(name="ftag", type=SearchFieldDataType.String, filterable=True),
              SearchableField(name="text", type=SearchFieldDataType.String, analyzer_name="en.microsoft"),
              SearchField(name="vector", type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                          searchable=True, vector_search_dimensions=E.shape[1], vector_search_profile_name="p")]
    vs = VectorSearch(algorithms=[HnswAlgorithmConfiguration(name="h")],
                      profiles=[VectorSearchProfile(name="p", algorithm_configuration_name="h")])
    ic.create_or_update_index(SearchIndex(name=INDEX, fields=fields, vector_search=vs))
    sc = SearchClient(ep, INDEX, cred)
    docs = [{"id": r.id.replace(".", "_"), "ftag": r.ftag, "text": r.text, "vector": E[i].tolist()}
            for i, r in enumerate(ch.itertuples())]
    for i in range(0, len(docs), 500):
        sc.upload_documents(docs[i:i + 500])
    Q = model.encode(q["query"].tolist(), normalize_embeddings=True, batch_size=64)
    res = {}
    for mode in ["keyword", "vector", "hybrid"]:
        ranked = []
        for text, v in zip(q["query"], Q):
            vq = [VectorizedQuery(vector=v.tolist(), k_nearest_neighbors=10, fields="vector")]
            kw = dict(search_text=text if mode != "vector" else None,
                      vector_queries=vq if mode != "keyword" else None, top=10, select=["ftag"])
            ranked.append([d["ftag"] for d in sc.search(**kw)])
        res[f"azure_ai_search_{mode}"] = evaluate(ranked, q)
    res["index_docs"] = len(docs)
    json.dump(res, open(f"{OUT}/azure_metrics.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


def answer(question):
    from azure.core.credentials import AzureKeyCredential
    from azure.search.documents import SearchClient
    from openai import AzureOpenAI
    sc = SearchClient(os.environ["AZURE_SEARCH_ENDPOINT"], INDEX, AzureKeyCredential(os.environ["AZURE_SEARCH_KEY"]))
    ctx = [f"[{d['ftag']}] {d['text']}" for d in sc.search(search_text=question, top=4, select=["ftag", "text"])]
    cli = AzureOpenAI(azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"], api_key=os.environ["AZURE_OPENAI_KEY"],
                      api_version="2024-06-01")
    msg = cli.chat.completions.create(model=os.environ["AZURE_OPENAI_DEPLOYMENT"], temperature=0, messages=[
        {"role": "system", "content": "Answer only from the CMS Appendix PP excerpts. Cite F-tags in brackets. "
                                      "If the excerpts do not answer, say so."},
        {"role": "user", "content": "Excerpts:\n" + "\n\n".join(ctx) + f"\n\nQuestion: {question}"}])
    print(msg.choices[0].message.content)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "prepare"
    {"prepare": prepare, "local": local, "azure": azure}.get(cmd, lambda: answer(" ".join(sys.argv[2:])))()
