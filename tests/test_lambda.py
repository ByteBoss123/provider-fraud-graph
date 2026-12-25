"""Lambda scorer, with S3 and DynamoDB replaced by in-memory fakes (no AWS calls)."""
import importlib
import io
import json
import math
import sys
import types

import pytest

MODEL = {"version": "t1", "intercept": 0.0, "features": ["x", "z"],
         "mean": [10.0, 0.0], "std": [2.0, 1.0], "coef": [1.0, -1.0]}


@pytest.fixture
def scorer(monkeypatch):
    store = {("models", "m.json"): json.dumps(MODEL).encode()}
    items = []

    class S3:
        def get_object(self, Bucket, Key):
            return {"Body": io.BytesIO(store[Bucket, Key])}

        def put_object(self, Bucket, Key, Body):
            store[Bucket, Key] = Body

    class Table:
        def batch_writer(self):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def put_item(self, Item):
            items.append(Item)

    fake = types.SimpleNamespace(
        client=lambda name: S3(),
        resource=lambda name: types.SimpleNamespace(Table=lambda table: Table()))
    monkeypatch.setitem(sys.modules, "boto3", fake)
    for k, v in {"TABLE": "t", "MODEL_BUCKET": "models", "MODEL_KEY": "m.json"}.items():
        monkeypatch.setenv(k, v)
    sys.modules.pop("lambda_function", None)
    yield importlib.import_module("lambda_function"), store, items
    sys.modules.pop("lambda_function", None)


def test_score_standardizes_and_treats_missing_as_average(scorer):
    fn, _, _ = scorer
    assert fn.score({"x": 10, "z": 0}) == 0.5
    assert fn.score({"x": 12, "z": 0}) == pytest.approx(1 / (1 + math.exp(-1)))
    assert fn.score({"x": None}) == 0.5


def test_handler_scores_each_line_and_writes_both_outputs(scorer):
    fn, store, items = scorer
    lines = [json.dumps({"ccn": "1", "features": {"x": 12, "z": 0}}), "",
             json.dumps({"ccn": "2", "features": {}})]
    store["b", "incoming/a b.jsonl"] = "\n".join(lines).encode()
    event = {"Records": [{"s3": {"bucket": {"name": "b"}, "object": {"key": "incoming/a+b.jsonl"}}}]}

    assert fn.handler(event, None) == {"scored": 2}
    assert [i["ccn"] for i in items] == ["1", "2"]
    assert len(store["b", "scored/a b.jsonl"].decode().splitlines()) == 2
