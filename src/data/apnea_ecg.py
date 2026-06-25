"""PhysioNet Apnea-ECG loader (open access, no credentialing).

Database: https://physionet.org/content/apnea-ecg/1.0.0/
70 single lead ECG recordings (100 Hz), each with per minute expert apnea
labels ('A' = apnea during that minute, 'N' = normal). I treat every minute as
a 60 s epoch through the shared Recording interface.

wfdb.dl_database does the downloading and only pulls the records I ask for into
data/apnea-ecg/.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import wfdb

from .base import ApneaDataset, Recording

DB_NAME = "apnea-ecg"
# the released, apnea annotated records (the a/b/c training set). the withheld
# test set x01-x35 has annotations too now but i stick to the labelled release
# set for a clean baseline.
RELEASE_RECORDS = (
    [f"a{i:02d}" for i in range(1, 21)]   # 20 apnea recordings
    + [f"b{i:02d}" for i in range(1, 6)]  # 5 borderline
    + [f"c{i:02d}" for i in range(1, 11)] # 10 control
)


class ApneaEcgDataset(ApneaDataset):
    name = "apnea-ecg"

    def __init__(self, data_dir: str | os.PathLike = "data/apnea-ecg",
                 records: list[str] | None = None):
        self.data_dir = Path(data_dir)
        self.records = records or RELEASE_RECORDS

    # ---- downloading / caching --------------------------------------------
    def ensure_downloaded(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        missing = [r for r in self.records
                   if not (self.data_dir / f"{r}.dat").exists()]
        if missing:
            wfdb.dl_database(DB_NAME, str(self.data_dir), records=missing,
                             annotators=["apn"])

    # ---- interface --------------------------------------------------------
    def subject_ids(self) -> list[str]:
        return list(self.records)

    def load_recording(self, subject_id: str) -> Recording:
        path = str(self.data_dir / subject_id)
        rec = wfdb.rdrecord(path)
        ann = wfdb.rdann(path, "apn")

        fs = float(rec.fs)
        signal = rec.p_signal.T.astype(np.float32)  # (n_channels, n_samples)
        channels = list(rec.sig_name)

        #each annotation marks the start of a 1 minute epoch, 'A' means apnea
        events = []
        for sample, symbol in zip(ann.sample, ann.symbol):
            if symbol == "A":
                events.append([sample / fs, 60.0])
        events_arr = np.array(events, dtype=float) if events else np.zeros((0, 2))

        return Recording(
            subject_id=subject_id,
            signal=signal,
            channels=channels,
            fs=fs,
            events=events_arr,
        )
