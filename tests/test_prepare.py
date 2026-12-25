"""Labels and derived billing features, on small hand-built inputs."""
import numpy as np
import pandas as pd
import prepare


def test_labels_only_use_exclusions_after_2015(tmp_path, monkeypatch):
    pd.DataFrame({
        "NPI": ["1111111111", "2222222222", "3333333333", "0000000000", "bad"],
        "EXCLTYPE": ["1128a1", "1128b4", "1128a1", "1128a1", "1128a1"],
        "EXCLDATE": ["20160101", "20200315", "20151231", "20180101", "20180101"],
    }).to_csv(tmp_path / "leie.csv", index=False)
    monkeypatch.setattr(prepare, "RAW", str(tmp_path))

    labels, before = prepare.load_labels()

    assert set(labels["NPI"]) == {"1111111111", "2222222222"}
    assert before == {"3333333333"}
    fraud = labels.set_index("NPI")["fraud_type"]
    assert fraud["1111111111"] and not fraud["2222222222"]  # 1128b4 is a license action


def test_edges_drop_self_loops_and_out_of_scope_providers(tmp_path, monkeypatch):
    (tmp_path / "pspp2015_30.csv").write_text(
        "1,2,10,5,1\n1,1,10,5,1\n1,9,10,5,1\n2,1,8,4,0\n")
    monkeypatch.setattr(prepare, "RAW", str(tmp_path))

    edges, total = prepare.load_edges({"1", "2"})

    assert total == 4
    assert list(zip(edges["a"], edges["b"])) == [("1", "2"), ("2", "1")]


def test_derived_ratios_handle_zero_denominators():
    p = pd.DataFrame({
        "ptype": ["A", "A", "A"],
        "tot_srvcs": [10.0, 20.0, 5.0],
        "tot_benes": [5.0, 5.0, 0.0],
        "tot_mdcr_pymt_amt": [100.0, 200.0, 50.0],
        "tot_sbmtd_chrg": [300.0, 300.0, 300.0],
        "tot_mdcr_alowd_amt": [100.0, 150.0, 0.0],
    })
    out = prepare.add_derived(p)
    assert out["srvcs_per_bene"].tolist()[:2] == [2.0, 4.0]
    assert np.isnan(out["srvcs_per_bene"].iloc[2])
    assert np.isnan(out["chrg_to_allowed"].iloc[2])
    assert abs(out["srvcs_per_bene_spec_z"].iloc[:2].sum()) < 1e-9
