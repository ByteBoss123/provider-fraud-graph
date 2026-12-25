"""The README's leakage controls, checked: held-out labels and edges must not reach features."""
import model
import numpy as np
import pandas as pd
import pytest

FEATURES = ["nbr_excl_share", "nbr_excl_count", "comm_excl_rate", "knn_pos_hits"]
TRAIN = np.array([True, True, True, False, False])


@pytest.fixture(autouse=True)
def fake_vector_index(monkeypatch):
    """Stand-in for Neo4j's vector index: every queried provider returns node 'e'."""
    queried = []

    def knn(ids, k):
        queried.extend(ids)
        return pd.DataFrame({"neighbor_npi": ["e"] * len(ids)})

    monkeypatch.setattr(model.graph, "knn", knn)
    return queried


def build(labels, extra_edges=()):
    nodes = pd.DataFrame({"npi": list("abcde"), "label": labels,
                          "community": [0, 0, 0, 0, 1], "degree": [1] * 5})
    rows = [("a", "b", 10, "train"), ("a", "d", 5, "train"), ("c", "d", 5, "train"), *extra_edges]
    edges = pd.DataFrame(rows, columns=["a", "b", "bene_count", "split"])
    return model.label_features(nodes, edges, TRAIN)


def test_flipping_test_labels_changes_nothing(fake_vector_index):
    base = build([1, 0, 0, 0, 0])
    flipped = build([1, 0, 0, 1, 1])
    pd.testing.assert_frame_equal(base[FEATURES], flipped[FEATURES])
    assert set(fake_vector_index) == {"a"}  # only train positives are queried


def test_held_out_edges_are_ignored():
    base = build([1, 0, 0, 0, 0])
    more = build([1, 0, 0, 0, 0], extra_edges=[("a", "e", 1000, "test")])
    pd.testing.assert_frame_equal(base[FEATURES], more[FEATURES])


def test_a_provider_never_sees_its_own_label():
    df = build([1, 0, 0, 0, 0]).set_index("npi")
    assert df.loc["a", "comm_excl_rate"] == 0     # the only positive excludes itself
    assert df.loc["b", "comm_excl_rate"] == 0.5   # 1 of the 2 other train nodes
    assert df.loc["a", "nbr_excl_share"] == 0


def test_neighbor_share_is_weighted_by_shared_patients():
    df = build([1, 0, 0, 0, 0], extra_edges=[("d", "a", 15, "train")]).set_index("npi")
    # d shares 5 + 15 with excluded a, and 5 with clean c
    assert df.loc["d", "nbr_excl_share"] == pytest.approx(20 / 25)


def test_ranking_metrics():
    y = np.zeros(1000)
    y[:10] = 1
    m = model.metrics(y, np.arange(1000, 0, -1.0))
    assert m["roc_auc"] == 1 and m["recall_top1pct"] == 1
    assert m["lift_top1pct"] == pytest.approx(100)
    assert m["precision_at_100"] == pytest.approx(0.10)
