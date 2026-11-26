# Databricks notebook source
# MAGIC %md
# MAGIC # Nursing-home penalty risk on Databricks (Delta + Spark + MLflow)
# MAGIC Input: `facility_features.csv` from the LTC ownership-graph run (real CMS Care Compare data,
# MAGIC one row per certified nursing home, ownership-graph features already joined).
# MAGIC
# MAGIC **Setup (Databricks Free Edition):** Catalog > `workspace` > `default` > Create volume `ltc`,
# MAGIC upload `facility_features.csv` into it (or paste a download link into the `src_url` widget), then Run all.

# COMMAND ----------

# MAGIC %pip install xgboost==2.1.4
# MAGIC %restart_python

# COMMAND ----------

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from pyspark.sql import functions as F
from sklearn.metrics import average_precision_score, roc_auc_score

CATALOG, SCHEMA = "workspace", "default"
SRC = f"/Volumes/{CATALOG}/{SCHEMA}/ltc/facility_features.csv"
TABLE = f"{CATALOG}.{SCHEMA}.ltc_facility_features"

# Optional: pull the CSV from a URL (e.g. a short-lived S3 presigned link) instead of a manual upload
dbutils.widgets.text("src_url", "")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.ltc")
if dbutils.widgets.get("src_url"):
    import urllib.request
    urllib.request.urlretrieve(dbutils.widgets.get("src_url"), SRC)

raw = spark.read.option("header", True).option("inferSchema", True).csv(SRC)
raw.write.mode("overwrite").format("delta").saveAsTable(TABLE)
df = spark.table(TABLE)
print(df.count(), "facilities")
display(df.groupBy("label").count())

# COMMAND ----------

# Spark aggregate: fine rate by ownership network size (Delta table -> Spark SQL)
display(spark.sql(f"""
  SELECT CASE WHEN network_size = 1 THEN '1' WHEN network_size <= 5 THEN '2-5'
              WHEN network_size <= 20 THEN '6-20' WHEN network_size <= 100 THEN '21-100' ELSE '100+' END AS network_bin,
         COUNT(*) AS facilities, ROUND(AVG(label), 4) AS fine_rate
  FROM {TABLE} GROUP BY 1 ORDER BY MIN(network_size)"""))

# COMMAND ----------

pdf = df.toPandas()
graph_feats = ["network_size", "n_owners", "co_owned_train", "co_owned_fine_rate", "has_co_owned"]
drop = {"ccn", "label", "split", "state", "ownership_type"}
num = [c for c in pdf.columns if c not in drop and pd.api.types.is_numeric_dtype(pdf[c])]
facility_feats = [c for c in num if c not in graph_feats]
for c in ["state", "ownership_type"]:
    pdf[c] = pdf[c].astype("category")
tr, te = pdf[pdf["split"] == "train"], pdf[pdf["split"] == "test"]

mlflow.set_experiment(f"/Users/{spark.sql('select current_user()').first()[0]}/ltc-penalty-risk")
mlflow.xgboost.autolog(log_models=True)
results = {}
for name, cols in {"facility_only": facility_feats + ["state", "ownership_type"],
                   "facility_plus_ownership_graph": num + ["state", "ownership_type"]}.items():
    with mlflow.start_run(run_name=name):
        m = xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                              colsample_bytree=0.7, tree_method="hist", enable_categorical=True, random_state=42)
        m.fit(tr[cols], tr["label"])
        s = m.predict_proba(te[cols])[:, 1]
        results[name] = {"roc_auc": roc_auc_score(te["label"], s), "pr_auc": average_precision_score(te["label"], s)}
        mlflow.log_metrics({f"test_{k}": v for k, v in results[name].items()})
print(pd.DataFrame(results).T)

# COMMAND ----------

# MAGIC %md
# MAGIC Paste the printed table back to Claude. Those numbers (and the Delta table / MLflow
# MAGIC experiment in your workspace) are what the resume line will cite.
