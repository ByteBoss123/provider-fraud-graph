#!/bin/bash
# EC2 user-data: runs the full pipeline on one instance, uploads results to S3, then terminates.
# BUCKET and RUN are substituted at launch time.
set -euxo pipefail
export AWS_DEFAULT_REGION=us-east-1
BUCKET="__BUCKET__"
RUN="__RUN__"
S3="s3://${BUCKET}/${RUN}"
exec > >(tee /var/log/pipeline.log) 2>&1

shutdown -h +240   # hard cost cap: instance terminates after 4 hours no matter what

status() {
  echo "$1 $(date -u +%FT%TZ)" | aws s3 cp - "${S3}/STATUS" || true
  aws s3 cp /var/log/pipeline.log "${S3}/pipeline.log" || true
}
fail() { status "FAILED at line $1"; shutdown -h now; }
trap 'fail $LINENO' ERR

status "STARTED"
dnf install -y docker python3.11 python3.11-pip unzip
systemctl start docker

mkdir -p /opt/run && cd /opt/run
aws s3 cp "s3://${BUCKET}/code/" . --recursive
python3.11 -m pip install --quiet pandas pyarrow xgboost scikit-learn mlflow neo4j
status "DEPS_OK"

mkdir -p data/raw data/processed outputs
if aws s3 ls "s3://${BUCKET}/cache/processed/prepare_stats.json"; then
  aws s3 cp "s3://${BUCKET}/cache/processed/" data/processed/ --recursive
  status "CACHE_OK"
else
  curl -fL --retry 5 -o data/raw/leie.csv \
    https://oig.hhs.gov/exclusions/downloadables/UPDATED.csv
  curl -fL --retry 5 -o data/raw/providers_2015.csv \
    https://data.cms.gov/sites/default/files/2025-11/efb7e2f9-b903-4f54-b57f-742f436c316f/MUP_PHY_R25_P05_V20_D15_Prov.csv
  curl -fL --retry 5 -o data/raw/pspp2015_30.csv \
    https://data.nber.org/physician-shared-patient-patterns/2015/pspp2015_30.csv
  sha256sum data/raw/* | tee data/processed/raw_sha256.txt
  status "DOWNLOADS_OK"
  PYTHONPATH=src python3.11 src/prepare.py
  aws s3 cp data/processed/ "s3://${BUCKET}/cache/processed/" --recursive
fi
aws s3 cp data/processed/prepare_stats.json "${S3}/prepare_stats.json"
status "PREPARE_OK"

IMG=neo4j:5.26-community
mkdir -p /opt/run/neo4j/data && chown -R 7474:7474 /opt/run/neo4j && chmod -R a+r /opt/run/data/processed
docker run --rm --user 7474:7474 -v /opt/run/neo4j/data:/data -v /opt/run/data/processed:/import "$IMG" \
  neo4j-admin database import full --nodes=Provider=/import/nodes.csv \
  --relationships=/import/rels.csv --overwrite-destination neo4j
docker run -d --name neo4j -p 7687:7687 -v /opt/run/neo4j/data:/data \
  -e NEO4J_AUTH=neo4j/fraudgraph123 \
  -e NEO4J_PLUGINS='["graph-data-science"]' \
  -e NEO4J_server_memory_heap_initial__size=12G \
  -e NEO4J_server_memory_heap_max__size=12G \
  -e NEO4J_server_memory_pagecache_size=6G \
  -e NEO4J_dbms_security_procedures_unrestricted='gds.*' \
  "$IMG"
for i in $(seq 1 90); do
  docker logs neo4j 2>&1 | grep -q "Started." && break
  sleep 10
done
docker logs neo4j 2>&1 | tail -20
status "NEO4J_UP"

PYTHONPATH=src python3.11 src/graph.py
aws s3 cp data/processed/graph_stats.json "${S3}/graph_stats.json"
status "GRAPH_OK"

PYTHONPATH=src python3.11 src/model.py
tar czf mlruns.tgz mlflow.db mlruns || tar czf mlruns.tgz mlflow.db
aws s3 cp outputs/ "${S3}/outputs/" --recursive
aws s3 cp mlruns.tgz "${S3}/mlruns.tgz"
aws s3 cp data/processed/test_scores_hashed.parquet "${S3}/test_scores_hashed.parquet"
status "DONE"
shutdown -h now
