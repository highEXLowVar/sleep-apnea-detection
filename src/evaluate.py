"""Evaluation: segment level scores plus the per recording apnea index.

The segment metrics (accuracy / F1 / AUROC / AUPRC) say how well each minute
gets classified. But the number that actually matters clinically is the per
recording event rate, the apnea minutes per hour, which is basically the
Apnea-Hypopnea Index (AHI). So i also report the predicted vs true index
correlation and the severity band agreement.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, roc_auc_score,
)


def segment_metrics(y_true, y_pred, y_prob=None) -> dict:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": _recall(y_true, y_pred, 1),
        "specificity": _recall(y_true, y_pred, 0),
        "n": int(len(y_true)),
        "prevalence": float(np.mean(y_true)),
    }
    if y_prob is not None and len(np.unique(y_true)) > 1:
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
        out["auprc"] = float(average_precision_score(y_true, y_prob))
    return out


def _recall(y_true, y_pred, cls) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = y_true == cls
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(y_pred[mask] == cls))


def per_recording_index(groups, y_true, y_pred, epoch_sec=60.0) -> dict:
    """Predicted vs true apnea index (events/hour) for each recording, plus the
    correlation and the severity band agreement across the recordings."""
    groups = np.asarray(groups)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rows, true_idx, pred_idx = [], [], []
    for sid in np.unique(groups):
        m = groups == sid
        hours = m.sum() * epoch_sec / 3600.0
        ti = y_true[m].sum() / hours
        pi = y_pred[m].sum() / hours
        rows.append({"subject": sid, "true_index": round(ti, 1),
                     "pred_index": round(pi, 1),
                     "true_sev": _severity(ti), "pred_sev": _severity(pi)})
        true_idx.append(ti)
        pred_idx.append(pi)
    corr = float(np.corrcoef(true_idx, pred_idx)[0, 1]) if len(rows) > 1 else float("nan")
    sev_agree = float(np.mean([r["true_sev"] == r["pred_sev"] for r in rows]))
    return {"per_recording": rows, "index_corr": corr, "severity_agreement": sev_agree}


def _severity(index: float) -> str:
    if index < 5:
        return "normal"
    if index < 15:
        return "mild"
    if index < 30:
        return "moderate"
    return "severe"


def confusion(y_true, y_pred) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=[0, 1])
