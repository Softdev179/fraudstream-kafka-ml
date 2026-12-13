"""Train, evaluate and export the fraud model.

Steps
 1. Simulate transactions and compute streaming features in event order.
 2. Split BY TIME: days 0-20 train, 21-24 validation, 25-29 test. A random split would
    leak future behaviour of the same cards into training and inflate the scores.
 3. Train XGBoost with ``scale_pos_weight`` for the ~1% fraud rate and early stopping
    on validation PR-AUC.
 4. Pick two thresholds on VALIDATION data, never on test:
      review  minimises expected cost = missed-fraud amount + review cost per alert
      block   lowest score at which precision >= 95% (auto-decline only when very sure)
 5. Report PR-AUC, ROC-AUC, recall/precision at each threshold, and money saved on TEST.
 6. Export to ONNX, check ONNX and XGBoost scores agree, and write model metadata and the
    golden parity file used by the Java tests.

Usage:  python -m fraudml.train --out artifacts
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from fraudml.features import FEATURE_NAMES, FeatureExtractor
from fraudml.simulate import DAY_MS, START_TS, generate

REVIEW_COST_INR = 150.0  # analyst time per alert reviewed
BLOCK_MIN_PRECISION = 0.95
TRAIN_DAYS, VAL_DAYS = 21, 4


def build_dataset(events) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    fx = FeatureExtractor()
    rows, labels, days, raw = [], [], [], []
    for t in events:
        d = asdict(t)
        rows.append(fx.extract(d))
        labels.append(t.is_fraud)
        days.append((t.ts - START_TS) // DAY_MS)
        raw.append(d)
    return (np.asarray(rows, dtype=np.float64), np.asarray(labels, dtype=np.int32),
            np.asarray(days), raw)


def pick_thresholds(y: np.ndarray, p: np.ndarray, amounts: np.ndarray) -> dict:
    """Review threshold: minimise (fraud amount missed) + REVIEW_COST * alerts.
    Block threshold: lowest threshold with precision >= BLOCK_MIN_PRECISION."""
    best_cost, review = float("inf"), 0.5
    for th in np.unique(np.round(p, 4)):
        flagged = p >= th
        cost = amounts[(y == 1) & ~flagged].sum() + REVIEW_COST_INR * flagged.sum()
        if cost < best_cost:
            best_cost, review = cost, float(th)
    precision, _, ths = precision_recall_curve(y, p)
    ok = np.where(precision[:-1] >= BLOCK_MIN_PRECISION)[0]
    block = float(ths[ok[0]]) if len(ok) else 0.99
    return {"review": round(review, 4), "block": round(max(block, review), 4)}


def summarise(y, p, amounts, th) -> dict:
    out = {"pr_auc": round(float(average_precision_score(y, p)), 4),
           "roc_auc": round(float(roc_auc_score(y, p)), 4),
           "transactions": int(len(y)), "frauds": int(y.sum())}
    for name, t in th.items():
        f = p >= t
        tp = int((f & (y == 1)).sum())
        out[name] = {"threshold": t, "flagged": int(f.sum()),
                     "precision": round(tp / max(int(f.sum()), 1), 4),
                     "recall": round(tp / max(int(y.sum()), 1), 4)}
    fraud_amount = float(amounts[y == 1].sum())
    caught = float(amounts[(y == 1) & (p >= th["review"])].sum())
    reviews = int((p >= th["review"]).sum())
    out["money"] = {"fraud_amount_inr": round(fraud_amount), "caught_amount_inr": round(caught),
                    "review_cost_inr": round(reviews * REVIEW_COST_INR),
                    "net_saving_inr": round(caught - reviews * REVIEW_COST_INR),
                    "amount_recall": round(caught / max(fraud_amount, 1), 4)}
    return out


def export_onnx(booster: xgb.Booster, n_features: int, path: Path) -> None:
    from onnxmltools import convert_xgboost
    from onnxmltools.convert.common.data_types import FloatTensorType

    # The ONNX converter only understands features named f0, f1, ...; the order is the
    # same, so drop the names on a copy.
    unnamed = booster.copy()
    unnamed.feature_names = None
    unnamed.feature_types = None
    onx = convert_xgboost(unnamed, initial_types=[("features", FloatTensorType([None, n_features]))],
                          target_opset=15)
    path.write_bytes(onx.SerializeToString())


def onnx_scores(path: Path, X: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    outputs = sess.run(None, {"features": X.astype(np.float32)})
    probs = outputs[1]  # [label, probabilities]
    return np.asarray(probs)[:, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", type=int, default=6000)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--publish", action="store_true",
                    help="copy the model into the Java service's resources and the golden file into its tests")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    events = generate(a.cards, a.days, a.seed)
    X, y, days, raw = build_dataset(events)
    amounts = X[:, 0]
    tr, va = days < TRAIN_DAYS, (days >= TRAIN_DAYS) & (days < TRAIN_DAYS + VAL_DAYS)
    te = days >= TRAIN_DAYS + VAL_DAYS
    print(f"{len(y)} events, fraud rate {y.mean():.2%}; train {tr.sum()}, val {va.sum()}, "
          f"test {te.sum()} ({time.time() - t0:.1f}s)")

    # XGBoost can't learn from 99:1 data with default weights: it would predict "legit"
    # for everything and still be 99% accurate. scale_pos_weight up-weights fraud.
    spw = float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
    params = {
        "objective": "binary:logistic", "eval_metric": "aucpr", "max_depth": 5, "eta": 0.08,
        "subsample": 0.9, "colsample_bytree": 0.9, "min_child_weight": 3,
        "scale_pos_weight": spw, "tree_method": "hist", "seed": a.seed, "nthread": 2,
    }
    dtr = xgb.DMatrix(X[tr], label=y[tr], feature_names=FEATURE_NAMES)
    dva = xgb.DMatrix(X[va], label=y[va], feature_names=FEATURE_NAMES)
    booster = xgb.train(params, dtr, num_boost_round=600, evals=[(dva, "val")],
                        early_stopping_rounds=40, verbose_eval=False)
    booster = booster[: booster.best_iteration + 1]  # keep only the trees that helped

    p_va = booster.predict(xgb.DMatrix(X[va], feature_names=FEATURE_NAMES))
    p_te = booster.predict(xgb.DMatrix(X[te], feature_names=FEATURE_NAMES))
    thresholds = pick_thresholds(y[va], p_va, amounts[va])
    metrics = {"validation": summarise(y[va], p_va, amounts[va], thresholds),
               "test": summarise(y[te], p_te, amounts[te], thresholds),
               "trees": int(booster.num_boosted_rounds()), "scale_pos_weight": round(spw, 2)}

    # Baseline the interviewer will ask about: simple rules on the same features.
    rule = ((X[te, 7] >= 3) | ((X[te, 12] >= 4) & (X[te, 13] == 1)) | ((X[te, 4] == 1) & (X[te, 6] == 2)))
    tp = int((rule & (y[te] == 1)).sum())
    metrics["test"]["rules_baseline"] = {"flagged": int(rule.sum()),
                                         "precision": round(tp / max(int(rule.sum()), 1), 4),
                                         "recall": round(tp / max(int(y[te].sum()), 1), 4)}

    gain = booster.get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    metrics["feature_importance"] = {k: round(v / total, 4)
                                     for k, v in sorted(gain.items(), key=lambda kv: -kv[1])}

    model_path = out / "fraud_model.onnx"
    export_onnx(booster, len(FEATURE_NAMES), model_path)
    booster.save_model(str(out / "fraud_model.json"))
    p_onnx = onnx_scores(model_path, X[te])
    max_diff = float(np.max(np.abs(p_onnx - p_te)))
    metrics["onnx_max_abs_diff_vs_xgboost"] = max_diff
    assert max_diff < 1e-4, f"ONNX export disagrees with XGBoost by {max_diff}"

    version = time.strftime("%Y%m%d-%H%M%S")
    meta = {"model_version": version, "features": FEATURE_NAMES, "thresholds": thresholds,
            "input_name": "features", "trained_on_days": TRAIN_DAYS, "seed": a.seed}
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Golden file for the Java parity test: every event of 25 cards that see fraud in the
    # test period and 25 other cards, from day 0, so window and history state is exercised.
    cards = sorted({r["card_id"] for r, d in zip(raw, days) if d >= TRAIN_DAYS + VAL_DAYS and r["is_fraud"]})[:25]
    cards += sorted({r["card_id"] for r in raw} - set(cards))[:25]
    keep = set(cards)
    fx, golden = FeatureExtractor(), []
    for r in raw:
        if r["card_id"] not in keep:
            continue
        f = fx.extract(r)
        golden.append({"txn": {k: v for k, v in r.items() if k not in ("is_fraud", "fraud_type")},
                       "features": f})
    gX = np.asarray([g["features"] for g in golden])
    for g, s in zip(golden, onnx_scores(model_path, gX)):
        g["score"] = float(s)
    (out / "golden_features.json").write_text(json.dumps(golden))

    if a.publish:
        import shutil

        svc = Path(__file__).resolve().parents[2] / "scoring-service" / "src"
        (svc / "main/resources/model").mkdir(parents=True, exist_ok=True)
        (svc / "test/resources").mkdir(parents=True, exist_ok=True)
        shutil.copy(model_path, svc / "main/resources/model/fraud_model.onnx")
        shutil.copy(out / "model_meta.json", svc / "main/resources/model/model_meta.json")
        shutil.copy(out / "golden_features.json", svc / "test/resources/golden_features.json")
        print(f"published model and golden file to {svc}")

    print(json.dumps({k: metrics[k] for k in ("test", "trees")}, indent=2))
    print(f"golden events: {len(golden)}; artifacts in {out}/ ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
