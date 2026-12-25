# Provider Fraud Graph: Shared-Patient Network Analytics for Healthcare Claims Risk

Can a provider's position in the Medicare referral network help flag who will later be excluded from federal health programs? This project builds a Neo4j graph of 318,056 Medicare providers and 8.1 million shared-patient relationships from real 2015 CMS data, labels each provider with whether HHS-OIG excluded them **after** 2015, and tests graph analytics (Cypher, Louvain community detection, FastRP embeddings, a vector index, link prediction) against a billing-only fraud model.

Everything runs end to end on one EC2 instance (about 22 minutes, under $1) and writes results to S3.

## Data (all real, all public)

| Source | What it gives | Rows used |
|---|---|---|
| [CMS Medicare Physician & Other Practitioners, by Provider, CY2015](https://data.cms.gov/sites/default/files/2025-11/efb7e2f9-b903-4f54-b57f-742f436c316f/MUP_PHY_R25_P05_V20_D15_Prov.csv) | Billing features per NPI (services, payments, charges, beneficiary mix, specialty, state) | 1,019,377 providers nationally |
| [CMS Physician Shared Patient Patterns, 2015, 30-day window](https://data.nber.org/physician-shared-patient-patterns/2015/pspp2015_30.csv) (NBER mirror) | Directed provider pairs that saw the same beneficiaries within 30 days, with beneficiary counts | 34,856,901 edges nationally |
| [HHS-OIG LEIE (List of Excluded Individuals/Entities)](https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv) | Exclusion authority and date per NPI | 9,023 rows with an NPI |

SHA-256 of the files used in the reported run:

```
e3c50a291e7ff5e333959fb44173552caaf1c3e8f3d5e1c95b4a79f05346f1eb  leie.csv (downloaded 2026-11-26)
cb6bda1d7b00cd476264b399e78bce15c19143b11c45a41904c8030c9bbf4214  providers_2015.csv
332b94cd6207e836a661cf058f5016b1abdc5e7a06a5f223bc8525349130e5ca  pspp2015_30.csv
```

**Label.** A provider is positive if its NPI appears in the LEIE with an exclusion date on or after 2016-01-01, i.e. after the 2015 observation year. Providers excluded before 2016 are dropped. All features come from 2015 data only.

**Scope.** The five states with the most post-2015 exclusions (CA, NY, FL, TX, MI): 318,056 providers, 766 positives (0.24%), and the 8,092,607 shared-patient edges with both ends inside those states.

## Pipeline

```
src/prepare.py   CMS + LEIE -> node/edge tables, Neo4j bulk-import CSVs, 90/10 random edge split
src/graph.py     Neo4j 5.26 + Graph Data Science: Cypher, Louvain, PageRank, degree,
                 clustering coefficient, FastRP (64-d), vector index on embeddings
src/model.py     node split 70/30, label-safe graph features, Isolation Forest + XGBoost,
                 link prediction, bootstrap CIs, MLflow (SQLite) tracking, Tableau extracts
infra/run_ec2.sh EC2 user-data: install, download, run all stages, upload to S3, self-terminate
```

Leakage controls:
- 10% of edges (`SHARES_TEST`) are hidden from every GDS projection and used only to score link prediction.
- Nodes are split 70/30 (stratified) before any label-derived feature is built. Neighbor exclusion share, community exclusion rate (leave-one-out) and vector-index kNN hits use training labels only.
- XGBoost early stopping uses a validation split carved out of the training nodes; test nodes are scored once.

## Tests

```bash
pip install -r requirements.txt pytest
python -m pytest -q
```

The tests run on small fixtures with no Neo4j, AWS or data download, and in GitHub Actions on every push to `main`. They check that:
- flipping held-out labels, or adding held-out edges, leaves every label-derived feature unchanged;
- a provider's own label never enters its community exclusion rate;
- only exclusions dated 2016 or later become labels;
- the Lambda scorer standardizes inputs and writes both outputs;
- the results table below matches `outputs/metrics.json`.

They do not re-run the full graph build or the Neo4j queries.

## Results (test set: 95,417 providers, 230 later excluded)

| Model | PR-AUC | ROC-AUC | Precision in top 100 | Lift in top 1% |
|---|---|---|---|---|
| Base rate | 0.0024 | 0.500 | 0.24% | 1.0x |
| Isolation Forest, billing (unsupervised) | 0.0042 | 0.623 | 1% | 2.2x |
| XGBoost, billing only | 0.0344 | 0.767 | 12% | 13.9x |
| **XGBoost, billing + graph structure** | **0.0423** | **0.769** | **12%** | **12.6x** |
| XGBoost, + train-label graph features | 0.0294 | 0.691 | 13% | 11.3x |

Findings:
1. **Excluded providers cluster.** Cypher counted 180 edges where both providers were later excluded. Random mixing at the observed endpoint rate predicts 50.8, so the observed count is **3.5x** chance.
2. **Louvain** found 83,139 communities (modularity 0.870). Among the 53 communities with 20+ providers, the highest-rate community with 100+ providers (1,725 providers, TX, mostly Family Practice) had 3.9x the base exclusion rate.
3. **Billing features carry most of the signal.** The billing-only XGBoost puts 45.7% of later-excluded providers in its top-scored decile and reaches PR-AUC 0.0344, 14x the base rate.
4. **Graph structure helps, but not significantly.** Adding degree, PageRank, clustering, community size and FastRP embeddings raised PR-AUC from 0.0344 to 0.0423 (17.5x the base rate). The bootstrap 95% CI on that gain is [-0.005, +0.022], which includes zero, so I don't claim it as a real improvement.
5. **Label-propagation features overfit.** Neighbor exclusion share was the model's top feature by gain, yet the model using it scored *worse* on held-out providers (PR-AUC 0.029; difference vs billing-only CI [-0.025, +0.015]) and trained to 1,997 trees without early stopping. Reported as a negative result.
6. **Link prediction works.** FastRP embeddings with a logistic-regression edge scorer reached ROC-AUC **0.980** on 200,000 held-out edges vs 200,000 random non-adjacent pairs, against 0.917 for a preferential-attachment baseline (ranking error, 1 - AUC, falls from 0.083 to 0.020).
7. **Fraud-authority labels only.** Scored against the subset excluded under fraud and program-crime authorities (1128a1, a3, b1, b2, b7; 109 test positives), the full model reached ROC-AUC 0.743 and 14.7x lift in the top 1%.

Specialties with the highest mean risk score on the test set: Pain Management, Internal Medicine, Podiatry, Physical Medicine and Rehabilitation, Family Practice (`outputs/specialty_risk.csv`).

## Limitations

- **Not LTC insurance claims.** No public dataset links LTC insurance claims to fraud outcomes. The main graph uses Medicare Part B provider data; the nursing-home extension below adds real long-term-care facility data (ownership and CMS fines), not insurance claims.
- **LEIE exclusion is not the same as fraud.** 244 of the 766 positives were excluded under 1128b4 (license revocation or suspension). Finding 7 restricts to fraud and program-crime authorities.
- **The current LEIE omits reinstated providers,** so some past exclusions are missing from the labels.
- **2015 is the latest year of shared-patient data CMS released.**
- **Easy negatives.** Link-prediction negatives are random non-adjacent pairs, which are easier to separate than hard negatives such as same-city pairs.
- **Louvain** has no seed option in GDS 2.x. It is run single-threaded for repeatability, but community IDs can change across GDS versions.

## Privacy

No NPI or provider name appears in `outputs/`. Outputs are aggregates (community, specialty, state, decile). Row-level test scores are written only with a truncated SHA-256 of the NPI and stay in the S3 bucket. A risk score here is a statistical association, not evidence of wrongdoing by any provider.

## Tableau dashboard

`outputs/` holds Tableau-ready extracts:

| File | Suggested sheet |
|---|---|
| `model_comparison.csv` | Bar chart: PR-AUC and lift by model, base-rate reference line |
| `lift_deciles.csv` | Line chart: cumulative capture by decile, one line per model |
| `communities.csv` | Scatter: community size vs exclusion rate, colored by state |
| `specialty_risk.csv` | Ranked bars: mean risk by specialty (filter: test providers >= 200) |
| `state_risk.csv` | Map or bars: exclusions and mean risk by state |
| `feature_importance.csv` | Horizontal bars: top 25 features by gain |
| `link_prediction.csv` | KPI tiles: ROC-AUC and AP, embeddings vs baseline |

## Extensions

### Long-Term Care: nursing-home ownership graph (`ltc/ltc_graph.py`)
Real CMS Care Compare files for every certified nursing home (Provider Information, Ownership, Penalties; October 2026 release, resolved through the Provider Data Catalog API at run time).

- Neo4j graph: 14,686 facilities, 62,678 owners, 164,388 `OWNED_BY` edges. GDS WCC found 1,700 ownership networks; Louvain found 1,876 communities (modularity 0.954).
- Label: facility fined at least once in the 3-year Penalties file (44.0% of facilities). Cross-sectional, not a forward prediction; every inspection, citation, complaint, abuse and penalty field is excluded from features.
- XGBoost on staffing, quality-measure, bed and ownership-type features: ROC-AUC 0.735, PR-AUC 0.688. Adding ownership-graph features (network size, owner count, Cypher-computed fine rate of co-owned facilities using training labels only) gave ROC-AUC 0.731; bootstrap 95% CI of the change [-0.009, +0.000]. **Ownership-graph features did not help.**
- Caveat: owners are matched on type + name, so common individual names merge unrelated people and create one very large component; network size is therefore unreliable. Matching on CMS PECOS associate IDs (SNF All Owners file) is the fix.

### Event-driven scoring on AWS (`ltc/lambda_function.py`)
S3 `ObjectCreated` on `events/incoming/*.jsonl` triggers Lambda `ltc-risk-scorer` (Python 3.12, no third-party packages), which scores each facility with the exported logistic-regression model and writes to DynamoDB table `ltc_facility_risk` and `events/scored/`.

- Live run: 4,406 held-out facilities scored and written to DynamoDB in one 8.1 s invocation (115 MB peak memory, 630 ms cold start).
- Parity check: ROC-AUC of the Lambda's scores against the labels is 0.7007, identical to the offline model (0.7007).

### Databricks (`databricks/ltc_penalty_model_databricks.py`)
Run on Databricks Free Edition (serverless): loaded the 14,686 facilities into Delta table `workspace.default.ltc_facility_features`, Spark SQL aggregates, two XGBoost models logged to MLflow. Facility-only ROC-AUC 0.728 / PR-AUC 0.685; with ownership-graph features 0.726 / 0.685, the same no-gain result as the AWS run (`databricks/databricks_run.json`).

### Azure AI Search RAG (`azure/ltc_regulation_rag.py`)
Corpus: CMS State Operations Manual Appendix PP (Rev. 225), 678 chunks across the 55 F-tags in that revision. Queries: the 54 distinct citation descriptions for those F-tags in 418,682 real nursing-home health citations (covering 147,815 citations).
- Local baselines: BM25 Recall@5 0.963 (MRR@10 0.913); MiniLM vectors 0.926; hybrid RRF 0.926. Citation descriptions reuse regulation wording, so this retrieval task is easy and keyword search wins.
- Azure AI Search (Free tier, index `ltc-appendix-pp`, 678 documents with 384-d vectors), run from Azure Cloud Shell: keyword Recall@5 0.963 (MRR@10 0.937); vector 0.907 (0.851); hybrid 0.944 (0.885). Citation-weighted Recall@5 is highest for hybrid (0.997). Grounded answers with Azure OpenAI (gpt-4.1-mini, temperature 0, hybrid top-4 context): the answer cited the correct F-tag for 90.7% of the 54 questions, exactly the share where retrieval had put the right section in the top 4, so generation lost nothing; 98.1% of answers cited only retrieved sections, and 1 answer gave no citation (`azure/outputs/azure_openai_answer_eval.json`).

### Multi-agent triage (`agents/ltc_triage_agents.py`)
LangGraph graph of four agents plus a guard: scorer (the logistic model the Lambda serves), evidence (the facility's real CMS inspection citations), regulation (Azure AI Search guidance for its top F-tags), investigator (Azure OpenAI gpt-4.1-mini, JSON decision), and a router that downgrades any escalation citing an F-tag the facility was never cited for.
- 200 held-out nursing homes (46.5% fined): agent escalations precision 0.593 / recall 0.753 / F1 0.664 vs the scorer alone at the same volume (118 flagged) 0.559 / 0.710 / 0.626. Small sample; no significance test.
- 98.5% of answers cited only F-tags in the facility's evidence; the router blocked 1 ungrounded escalation.
- Hallucination trap: 30 facilities with evidence removed; 30/30 cited nothing.

## Reproduce

Requires an AWS account. About $0.25/hour on r5.xlarge; the reported run took about 22 minutes, and the script schedules a hard shutdown at 4 hours.

1. Create an S3 bucket and an EC2 instance role with `s3:GetObject`, `s3:PutObject` and `s3:ListBucket` on it.
2. Upload `src/` to `s3://<bucket>/code/src/`.
3. Replace `__BUCKET__` and `__RUN__` in `infra/run_ec2.sh` and launch an Amazon Linux 2023 r5.xlarge (60 GB gp3) with it as user data, the role attached and shutdown behavior set to terminate.
4. Watch `s3://<bucket>/<run>/STATUS`. Results land in `s3://<bucket>/<run>/outputs/`, the MLflow SQLite store in `mlruns.tgz`.

Local dependencies: `pip install -r requirements.txt` (Neo4j 5.26 with the GDS plugin runs in Docker).
