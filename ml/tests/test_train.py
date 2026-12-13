import json

import numpy as np

from fraudml import train
from fraudml.train import pick_thresholds


def test_thresholds_prefer_catching_expensive_fraud():
    y = np.array([0] * 98 + [1, 1])
    p = np.array([0.1] * 97 + [0.6, 0.7, 0.9])
    amounts = np.array([100.0] * 98 + [50_000.0, 50_000.0])
    th = pick_thresholds(y, p, amounts)
    # Missing either 50,000 fraud costs far more than one 150 review, so review must catch both.
    assert th["review"] <= 0.7
    assert th["block"] >= th["review"]


def test_training_pipeline_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.argv", ["train", "--cards", "400", "--days", "30", "--out", str(tmp_path)])
    train.main()
    meta = json.loads((tmp_path / "model_meta.json").read_text())
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    golden = json.loads((tmp_path / "golden_features.json").read_text())
    assert len(meta["features"]) == 16 and meta["input_name"] == "features"
    assert metrics["onnx_max_abs_diff_vs_xgboost"] < 1e-4
    assert 0 < metrics["test"]["pr_auc"] <= 1
    assert golden and len(golden[0]["features"]) == 16 and 0 <= golden[0]["score"] <= 1
    assert (tmp_path / "fraud_model.onnx").stat().st_size > 0
