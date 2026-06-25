"""Turning epochs from any ApneaDataset into arrays the models can use.

Two outputs:
  * build_feature_matrix -> (X, y, groups) for the gradient boosted baseline.
  * build_raw_windows    -> (X_raw, y, groups) for the 1D-CNN.

groups holds the subject id for each row so the cross validation and the
train/test splits stay subject wise (no epochs from one patient leaking across
the split, which would blow the scores up on physiological data).
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

from .data.base import ApneaDataset
from .features import FEATURE_NAMES, extract_features


def build_feature_matrix(dataset: ApneaDataset, epoch_sec: float = 60.0,
                         overlap: float = 0.0, verbose: bool = True):
    X, y, groups = [], [], []
    sids = dataset.subject_ids()
    it = tqdm(sids, desc=f"{dataset.name}: features", disable=not verbose)
    for sid in it:
        rec = dataset.load_recording(sid)
        for ep in rec.epochs(epoch_sec=epoch_sec, overlap=overlap):
            X.append(extract_features(ep))
            y.append(ep.label)
            groups.append(ep.subject_id)
    return (np.asarray(X, dtype=np.float32),
            np.asarray(y, dtype=np.int64),
            np.asarray(groups))


def build_raw_windows(dataset: ApneaDataset, epoch_sec: float = 60.0,
                      target_fs: float = 100.0, overlap: float = 0.0,
                      verbose: bool = True):
    X, y, groups = [], [], []
    sids = dataset.subject_ids()
    it = tqdm(sids, desc=f"{dataset.name}: raw windows", disable=not verbose)
    n_target = int(round(epoch_sec * target_fs))
    for sid in it:
        rec = dataset.load_recording(sid)
        for ep in rec.epochs(epoch_sec=epoch_sec, overlap=overlap):
            w = ep.signal[0]
            if len(w) != n_target:  # guarding against an off by one at the tail
                w = np.interp(np.linspace(0, 1, n_target),
                              np.linspace(0, 1, len(w)), w)
            #per epoch z-norm, takes out the lead/gain diferences between patients
            std = w.std() or 1.0
            X.append(((w - w.mean()) / std).astype(np.float32))
            y.append(ep.label)
            groups.append(ep.subject_id)
    return (np.asarray(X, dtype=np.float32)[:, None, :],  # (N, 1, L)
            np.asarray(y, dtype=np.int64),
            np.asarray(groups))


__all__ = ["build_feature_matrix", "build_raw_windows", "FEATURE_NAMES"]
