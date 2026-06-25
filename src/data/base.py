"""Shared dataset interface for the apnea detection sources.

Every dataset (PhysioNet Apnea-ECG, UCD PSG and later the Human Sleep Project)
implements ApneaDataset. The preprocessing, feature, model and evaluation code
only ever touches this interface, so switching the data source is basically a
one line change in the training scripts.

The thing we label is a fixed length epoch (60 s by default, which lines up
with the Apnea-ECG per minute labels and the usual PSG scoring resolution).
Each epoch keeps the raw signal window, a binary apnea label, the subject id
(so the splits stay leakage free) and the sampling rate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np


@dataclass(frozen=True)
class Epoch:
    """One labelled signal window."""

    subject_id: str          #recording / patient id, keeps the splits subject-wise
    signal: np.ndarray       # shape (n_channels, n_samples), float32
    channels: Sequence[str]  # channel names, len == n_channels
    fs: float                # samplng rate in hz
    label: int               # 1 = apnea/hypopnea event present, 0 = normal
    start_sec: float         # where the epoch starts inside the recording


@dataclass(frozen=True)
class Recording:
    """A full overnight recording, cut into epochs on demand."""

    subject_id: str
    signal: np.ndarray       # (n_channels, n_samples)
    channels: Sequence[str]
    fs: float
    events: np.ndarray       # (n_events, 2): [start_sec, duration_sec] of apnea events

    def epochs(self, epoch_sec: float = 60.0, overlap: float = 0.0) -> Iterator[Epoch]:
        """Cutting the recording into fixed windows and labelling each one by how
        much it overlaps a scored breathing event.

        an epoch counts as positive if a scored apnea/hypopnea event overlaps it
        by at least min_event_overlap seconds (10 s, because a real clinical
        event is >= 10 s by definition).
        """
        step = epoch_sec * (1.0 - overlap)
        n_samples = self.signal.shape[1]
        total_sec = n_samples / self.fs
        min_event_overlap = 10.0

        t = 0.0
        while t + epoch_sec <= total_sec:
            label = int(_overlaps(self.events, t, t + epoch_sec, min_event_overlap))
            i0 = int(round(t * self.fs))
            i1 = i0 + int(round(epoch_sec * self.fs))
            yield Epoch(
                subject_id=self.subject_id,
                signal=self.signal[:, i0:i1].astype(np.float32),
                channels=self.channels,
                fs=self.fs,
                label=label,
                start_sec=t,
            )
            t += step


def _overlaps(events: np.ndarray, w0: float, w1: float, min_overlap: float) -> bool:
    if events.size == 0:
        return False
    e0 = events[:, 0]
    e1 = events[:, 0] + events[:, 1]
    overlap = np.minimum(e1, w1) - np.maximum(e0, w0)
    return bool(np.any(overlap >= min_overlap))


class ApneaDataset:
    """Base source. Subclasses download/cache and hand back Recordings."""

    name: str = "base"

    def subject_ids(self) -> list[str]:
        raise NotImplementedError

    def load_recording(self, subject_id: str) -> Recording:
        raise NotImplementedError

    def recordings(self) -> Iterator[Recording]:
        for sid in self.subject_ids():
            yield self.load_recording(sid)
