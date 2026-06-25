"""Per epoch feature extraction for the gradient boosted baseline.

This is built around single lead ECG (Apnea-ECG). Apnea episodes mess with the
heart rate variability (the cyclical bradycardia/tachycardia) and with the ECG
derived respiration (EDR) signal. So i find the R-peaks, then summarise HRV in
the time and frequency domains plus one EDR respiration band feature.

For full PSG / HSP you'd add airflow, effort and SpO2 desaturation features to
FEATURE_NAMES. The model and the evaluation code don't care which features are
present.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import signal as sps
from scipy.interpolate import interp1d

from .data.base import Epoch

FEATURE_NAMES = [
    "n_beats", "mean_rr", "sdnn", "rmssd", "pnn50",
    "mean_hr", "std_hr", "min_hr", "max_hr",
    "lf_power", "hf_power", "lf_hf_ratio", "total_power",
    "edr_resp_power", "edr_resp_peak_freq",
    "ecg_std", "ecg_skew_proxy",
]


def _r_peaks(ecg: np.ndarray, fs: float) -> np.ndarray:
    """Simple R-peak detector: band pass, square, then find the peaks.

    I avoid a heavy QRS detector here so the feature extraction stays quick over
    tens of thousands of epochs. its good enough for HRV summary stats.
    """
    nyq = fs / 2.0
    lo, hi = 5.0 / nyq, min(20.0, nyq - 1) / nyq
    b, a = sps.butter(2, [lo, hi], btype="band")
    filt = sps.filtfilt(b, a, ecg)
    energy = filt ** 2
    #moving average integration over roughly 150 ms
    win = max(1, int(0.150 * fs))
    energy = np.convolve(energy, np.ones(win) / win, mode="same")
    thresh = np.mean(energy) + 0.5 * np.std(energy)
    min_dist = int(0.3 * fs)  # refractory period, caps it at about 200 bpm
    peaks, _ = sps.find_peaks(energy, height=thresh, distance=min_dist)
    return peaks


def extract_features(epoch: Epoch) -> np.ndarray:
    """Returning a fixed length feature vector that lines up with FEATURE_NAMES."""
    ecg = epoch.signal[0].astype(float)
    fs = epoch.fs
    feats = {k: 0.0 for k in FEATURE_NAMES}

    feats["ecg_std"] = float(np.std(ecg))
    # cheap asymmetry proxy (median vs mean), stays robust to the scale
    rng = np.ptp(ecg) or 1.0
    feats["ecg_skew_proxy"] = float((np.mean(ecg) - np.median(ecg)) / rng)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        peaks = _r_peaks(ecg, fs)

    if len(peaks) < 4:
        return np.array([feats[k] for k in FEATURE_NAMES], dtype=np.float32)

    t_peaks = peaks / fs
    rr = np.diff(t_peaks)                      # seconds
    rr = rr[(rr > 0.3) & (rr < 2.0)]           # gating to physiological rr only
    if len(rr) < 3:
        return np.array([feats[k] for k in FEATURE_NAMES], dtype=np.float32)

    hr = 60.0 / rr
    feats["n_beats"] = float(len(peaks))
    feats["mean_rr"] = float(np.mean(rr))
    feats["sdnn"] = float(np.std(rr))
    feats["rmssd"] = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
    feats["pnn50"] = float(np.mean(np.abs(np.diff(rr)) > 0.05))
    feats["mean_hr"] = float(np.mean(hr))
    feats["std_hr"] = float(np.std(hr))
    feats["min_hr"] = float(np.min(hr))
    feats["max_hr"] = float(np.max(hr))

    #frequency domain hrv: resampling the tachogram to 4 hz then a welch psd
    lf, hf, total = _hrv_freq(t_peaks, rr)
    feats["lf_power"] = lf
    feats["hf_power"] = hf
    feats["lf_hf_ratio"] = float(lf / hf) if hf > 0 else 0.0
    feats["total_power"] = total

    # edr: the r-peak amplitude series carries the breathing, power in 0.1-0.5 hz
    resp_power, resp_freq = _edr(ecg, peaks, fs)
    feats["edr_resp_power"] = resp_power
    feats["edr_resp_peak_freq"] = resp_freq

    return np.array([feats[k] for k in FEATURE_NAMES], dtype=np.float32)


def _hrv_freq(t_peaks: np.ndarray, rr: np.ndarray) -> tuple[float, float, float]:
    try:
        fs_rs = 4.0
        t_rr = t_peaks[1:]
        t_uniform = np.arange(t_rr[0], t_rr[-1], 1.0 / fs_rs)
        if len(t_uniform) < 8:
            return 0.0, 0.0, 0.0
        f = interp1d(t_rr, rr, kind="linear", fill_value="extrapolate")
        rr_u = f(t_uniform) - np.mean(rr)
        freqs, psd = sps.welch(rr_u, fs=fs_rs, nperseg=min(256, len(rr_u)))
        lf = float(np.trapz(psd[(freqs >= 0.04) & (freqs < 0.15)],
                            freqs[(freqs >= 0.04) & (freqs < 0.15)]))
        hf = float(np.trapz(psd[(freqs >= 0.15) & (freqs < 0.40)],
                            freqs[(freqs >= 0.15) & (freqs < 0.40)]))
        total = float(np.trapz(psd, freqs))
        return lf, hf, total
    except Exception:
        return 0.0, 0.0, 0.0


def _edr(ecg: np.ndarray, peaks: np.ndarray, fs: float) -> tuple[float, float]:
    try:
        amp = ecg[peaks]
        t_peaks = peaks / fs
        fs_rs = 4.0
        t_uniform = np.arange(t_peaks[0], t_peaks[-1], 1.0 / fs_rs)
        if len(t_uniform) < 8:
            return 0.0, 0.0
        f = interp1d(t_peaks, amp, kind="linear", fill_value="extrapolate")
        edr = f(t_uniform) - np.mean(amp)
        freqs, psd = sps.welch(edr, fs=fs_rs, nperseg=min(256, len(edr)))
        band = (freqs >= 0.1) & (freqs < 0.5)
        if not np.any(band):
            return 0.0, 0.0
        power = float(np.trapz(psd[band], freqs[band]))
        peak_freq = float(freqs[band][np.argmax(psd[band])])
        return power, peak_freq
    except Exception:
        return 0.0, 0.0
