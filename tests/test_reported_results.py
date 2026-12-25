"""The README's headline table must match the saved run in outputs/metrics.json."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROWS = {
    "isolation_forest_billing": "| Isolation Forest, billing (unsupervised) |",
    "xgb_billing": "| XGBoost, billing only |",
    "xgb_billing_structural": "| **XGBoost, billing + graph structure** |",
    "xgb_full_graph": "| XGBoost, + train-label graph features |",
}


@pytest.mark.parametrize("name", ROWS)
def test_readme_matches_saved_metrics(name):
    m = json.loads((ROOT / "outputs/metrics.json").read_text())[name]
    lines = (ROOT / "README.md").read_text().splitlines()
    row = next(line for line in lines if line.startswith(ROWS[name]))
    pr, roc, prec, lift = [c.strip(" *") for c in row.split("|")[2:6]]
    assert pr == f"{m['pr_auc']:.4f}"
    assert roc == f"{m['roc_auc']:.3f}"
    assert prec == f"{m['precision_at_100']:.0%}"
    assert lift == f"{m['lift_top1pct']:.1f}x"
