"""Human Sleep Project (BDSP) adapter, restricted access.

HSP v2.0 (DOI 10.60508/qjbv-hg78): 26,200 PSG studies / 19,492 patients from
the Massachusetts General Hospital sleep lab. The signals are EDF and the
respiratory event annotations are CSV (obstructive / central / mixed apnea,
hypopnea, RERA), plus sleep stages and arousals.

This is not open data. You have to be a credentialed bdsp.io user, sign the
Data Use Agreement, do the training and read from the BDSP S3 access point.
There is a no redistribution clause so the raw data has to stay local or in
your own bucket, never commit it.

I wrote this adapter against the documented schema so it drops into the same
pipeline as Apnea-ECG. The two spots marked CONFIRM still need checking against
the real files once i get a sample (channel naming and the annotation column
names move around a bit between BDSP releases).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .base import ApneaDataset, Recording

# the respiratory events that count as a positive apnea/hypopnea here
APNEA_EVENT_TYPES = {
    "obstructive apnea",
    "central apnea",
    "mixed apnea",
    "hypopnea",
    # leaving "rera" out on purpose, its an arousal not an apnea/hypopnea, so
    # only add it back if you are going for RDI instead of AHI
}

# the breathing channels i'd rather use for a focused model (airflow + effort
# + spo2). CONFIRM against the actual EDF headers, the names vary by machine.
PREFERRED_CHANNELS = ["airflow", "abd", "chest", "spo2", "nasal pressure"]


class HspDataset(ApneaDataset):
    name = "hsp"

    def __init__(self, data_dir: str | os.PathLike,
                 channels: list[str] | None = None):
        self.data_dir = Path(data_dir)
        self.channels = channels or PREFERRED_CHANNELS

    def subject_ids(self) -> list[str]:
        #one study is one .edf with a matching annotation .csv next to it
        return sorted(p.stem for p in self.data_dir.glob("*.edf"))

    def load_recording(self, subject_id: str) -> Recording:
        import pyedflib  # importing late so the open data path doesnt need the edf dep

        edf_path = self.data_dir / f"{subject_id}.edf"
        ann_path = self.data_dir / f"{subject_id}.csv"

        with pyedflib.EdfReader(str(edf_path)) as f:
            labels = [s.lower() for s in f.getSignalLabels()]
            wanted = [i for i, lab in enumerate(labels)
                      if any(c in lab for c in self.channels)]  # CONFIRM matching
            if not wanted:
                wanted = list(range(f.signals_in_file))
            fs = float(f.getSampleFrequency(wanted[0]))
            # assuming the chosen channels share a sample rate (no resampling)
            sigs = [f.readSignal(i) for i in wanted]
            n = min(len(s) for s in sigs)
            signal = np.stack([s[:n] for s in sigs]).astype(np.float32)
            channels = [labels[i] for i in wanted]

        events = self._load_events(ann_path)
        return Recording(subject_id, signal, channels, fs, events)

    @staticmethod
    def _load_events(ann_path: Path) -> np.ndarray:
        df = pd.read_csv(ann_path)
        # CONFIRM the column names against the real annotation csv
        type_col = _first_present(df, ["event", "annotation", "type", "label"])
        start_col = _first_present(df, ["start_sec", "start", "onset", "time"])
        dur_col = _first_present(df, ["duration", "dur", "length"])

        types = df[type_col].astype(str).str.lower().str.strip()
        mask = types.isin(APNEA_EVENT_TYPES)
        sel = df.loc[mask]
        if sel.empty:
            return np.zeros((0, 2))
        return np.column_stack([
            sel[start_col].astype(float).to_numpy(),
            sel[dur_col].astype(float).to_numpy(),
        ])


def _first_present(df: pd.DataFrame, candidates: list[str]) -> str:
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in cols:
            return cols[cand]
    raise KeyError(f"None of {candidates} found in annotation columns {list(df.columns)}")
