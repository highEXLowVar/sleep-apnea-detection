"""Training and cross validating the gradient boosted apnea baseline on Apnea-ECG.

Subject wise GroupKFold so no patient shows up in both train and validation.
The out of fold predictions get pooled for honest segment + per recording
metrics.

Usage:
    python -m scripts.train_baseline                 # full release set
    python -m scripts.train_baseline --quick         # 6 records, fast smoke test
    python -m scripts.train_baseline --folds 5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

from src.data.apnea_ecg import RELEASE_RECORDS, ApneaEcgDataset
from src.evaluate import per_recording_index, segment_metrics, confusion
from src.preprocessing import FEATURE_NAMES, build_feature_matrix

ART = Path("artifacts")


def get_data(records, cache: Path):
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        print(f"Loaded cached features from {cache}  X={d['X'].shape}")
        return d["X"], d["y"], d["groups"]
    ds = ApneaEcgDataset(records=records)
    ds.ensure_downloaded()
    X, y, groups = build_feature_matrix(ds)
    ART.mkdir(exist_ok=True)
    np.savez(cache, X=X, y=y, groups=groups)
    print(f"Built and cached features  X={X.shape}  -> {cache}")
    return X, y, groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    records = RELEASE_RECORDS[:6] if args.quick else RELEASE_RECORDS
    tag = "quick" if args.quick else "full"
    cache = ART / f"apnea_ecg_features_{tag}.npz"

    X, y, groups = get_data(records, cache)
    print(f"Epochs: {len(y)} | apnea prevalence: {y.mean():.3f} | "
          f"subjects: {len(np.unique(groups))}")

    n_splits = min(args.folds, len(np.unique(groups)))
    gkf = GroupKFold(n_splits=n_splits)
    oof_prob = np.zeros(len(y), dtype=float)

    #dealing with the class imbalance through scale_pos_weight
    for k, (tr, va) in enumerate(gkf.split(X, y, groups), 1):
        spw = (y[tr] == 0).sum() / max(1, (y[tr] == 1).sum())
        clf = XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
            eval_metric="logloss", n_jobs=-1, tree_method="hist",
        )
        clf.fit(X[tr], y[tr])
        oof_prob[va] = clf.predict_proba(X[va])[:, 1]
        fold_auc = segment_metrics(y[va], (oof_prob[va] > 0.5).astype(int),
                                   oof_prob[va]).get("auroc", float("nan"))
        print(f"  fold {k}/{n_splits}  val_subjects={len(np.unique(groups[va]))}  "
              f"AUROC={fold_auc:.3f}")

    oof_pred = (oof_prob > 0.5).astype(int)
    seg = segment_metrics(y, oof_pred, oof_prob)
    rec = per_recording_index(groups, y, oof_pred)
    cm = confusion(y, oof_pred)

    print("\n=== Out-of-fold segment metrics ===")
    for k, v in seg.items():
        print(f"  {k:12s}: {v:.4f}" if isinstance(v, float) else f"  {k:12s}: {v}")
    print(f"\nConfusion matrix [rows=true 0/1, cols=pred 0/1]:\n{cm}")
    print(f"\nPer-recording apnea-index correlation: {rec['index_corr']:.3f}")
    print(f"Severity-band agreement: {rec['severity_agreement']:.3f}")

    #retraining one final model on all the data and saving it with the feature names
    spw = (y == 0).sum() / max(1, (y == 1).sum())
    final = XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=spw, eval_metric="logloss",
        n_jobs=-1, tree_method="hist",
    )
    final.fit(X, y)
    final.save_model(str(ART / f"baseline_xgb_{tag}.json"))

    importances = dict(sorted(
        zip(FEATURE_NAMES, final.feature_importances_.tolist()),
        key=lambda kv: kv[1], reverse=True))
    results = {"segment": seg, "index_corr": rec["index_corr"],
               "severity_agreement": rec["severity_agreement"],
               "confusion": cm.tolist(), "feature_importance": importances,
               "per_recording": rec["per_recording"]}
    (ART / f"baseline_results_{tag}.json").write_text(json.dumps(results, indent=2))
    print(f"\nSaved model + results to {ART}/  (top features: "
          f"{list(importances)[:5]})")


if __name__ == "__main__":
    main()
