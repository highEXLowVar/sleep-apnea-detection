"""Exporting the apnea demo window as compact JSON for the website chart.

Same data the static figure uses (PhysioNet record a03, minutes 180-210), just
written out as small arrays the React/SVG component can render responsively:
  - hr:      downsampled [minute_offset, bpm] points of instantaneous heart rate
  - minutes: per minute {apnea: 0/1 (expert), prob: model apnea probability}

Writes to artifacts/chart_data.json. I round the numbers to keep it tiny.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

from src.data.apnea_ecg import ApneaEcgDataset
from src.data.base import Epoch
from src.features import _r_peaks, extract_features

RECORD = "a03"
WIN_MIN = (180, 210)
N_HR_POINTS = 480  # how many points to downsample the hr trace down to


def main():
    ds = ApneaEcgDataset(records=[RECORD])
    ds.ensure_downloaded()
    rec = ds.load_recording(RECORD)
    fs = rec.fs
    ecg = rec.signal[0]

    i0, i1 = int(WIN_MIN[0] * 60 * fs), int(WIN_MIN[1] * 60 * fs)
    seg = ecg[i0:i1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        peaks = _r_peaks(seg, fs)
    tb = peaks / fs
    rr = np.diff(tb)
    hr = 60.0 / rr
    good = (rr > 0.3) & (rr < 2.0)
    t_min = tb[1:][good] / 60.0          # minutes into the window (0..30)
    hr = hr[good]

    #downsampling the hr trace to keep the json small but the shape intact
    if len(hr) > N_HR_POINTS:
        idx = np.linspace(0, len(hr) - 1, N_HR_POINTS).astype(int)
        t_min, hr = t_min[idx], hr[idx]
    hr_points = [[round(float(t), 3), round(float(b), 1)] for t, b in zip(t_min, hr)]

    minute_starts = np.arange(WIN_MIN[0], WIN_MIN[1])
    ev = rec.events

    def is_apnea(m):
        s = m * 60.0
        return bool(np.any((ev[:, 0] < s + 60) & (ev[:, 0] + ev[:, 1] > s))) if ev.size else False

    model = XGBClassifier()
    model.load_model(str(Path("artifacts/baseline_xgb_full.json")))
    feats = []
    for m in minute_starts:
        a, b = int(m * 60 * fs), int((m + 1) * 60 * fs)
        feats.append(extract_features(Epoch(RECORD, ecg[a:b][None, :], rec.channels, fs, 0, m * 60.0)))
    prob = model.predict_proba(np.array(feats, dtype=np.float32))[:, 1]

    minutes = [
        {"apnea": int(is_apnea(m)), "prob": round(float(p), 3)}
        for m, p in zip(minute_starts, prob)
    ]

    payload = {
        "record": RECORD,
        "source": "PhysioNet Apnea-ECG",
        "windowMinutes": WIN_MIN[1] - WIN_MIN[0],
        "hrRange": [int(np.floor(hr.min() / 10) * 10), int(np.ceil(hr.max() / 10) * 10)],
        "hr": hr_points,
        "minutes": minutes,
    }
    out = Path("artifacts/chart_data.json")
    out.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"Wrote {out}  ({out.stat().st_size} bytes, {len(hr_points)} hr points, "
          f"{len(minutes)} minutes, apnea minutes={sum(m['apnea'] for m in minutes)})")


if __name__ == "__main__":
    main()
