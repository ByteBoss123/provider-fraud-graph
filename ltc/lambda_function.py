"""Event-driven scorer: S3 ObjectCreated (incoming/*.jsonl) -> score each facility -> DynamoDB + S3.

Each line: {"ccn": "...", "features": {name: value, ...}}. The model (standardized logistic
regression exported by ltc_graph.py) is read from S3 once per container. No third-party packages.
"""
import json
import math
import os
import time
import urllib.parse

import boto3

s3 = boto3.client("s3")
table = boto3.resource("dynamodb").Table(os.environ["TABLE"])
MODEL_BUCKET, MODEL_KEY = os.environ["MODEL_BUCKET"], os.environ["MODEL_KEY"]
_model = None


def model():
    global _model
    if _model is None:
        _model = json.loads(s3.get_object(Bucket=MODEL_BUCKET, Key=MODEL_KEY)["Body"].read())
    return _model


def score(feats):
    m = model()
    z = m["intercept"]
    for name, mu, sd, w in zip(m["features"], m["mean"], m["std"], m["coef"]):
        v = feats.get(name)
        x = 0.0 if v is None else (float(v) - mu) / sd
        z += w * x
    return 1.0 / (1.0 + math.exp(-z))


def handler(event, context):
    done = 0
    for rec in event["Records"]:
        bucket = rec["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(rec["s3"]["object"]["key"])
        t0 = time.time()
        lines = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode().splitlines()
        out = []
        with table.batch_writer() as bw:
            for line in lines:
                if not line.strip():
                    continue
                r = json.loads(line)
                p = score(r["features"])
                item = {"ccn": r["ccn"], "risk": str(round(p, 6)), "model": model()["version"],
                        "source_key": key, "scored_at": int(time.time())}
                bw.put_item(Item=item)
                out.append({**item, "label": r.get("label")})
        ms = (time.time() - t0) * 1000
        s3.put_object(Bucket=bucket, Key=key.replace("incoming/", "scored/"),
                      Body="\n".join(json.dumps(o) for o in out).encode())
        print(json.dumps({"key": key, "records": len(out), "batch_ms": round(ms, 1)}))
        done += len(out)
    return {"scored": done}
