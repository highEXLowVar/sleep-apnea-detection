"""Making the website figure from the trained baseline on real Apnea-ECG data.

The point is to show the physiology the model leans on: during obstructive
apnea the heart rate swings around (the cyclical bradycardia/tachycardia). So i
plot the instantaneous heart rate across a real overnight stretch, shade the
expert scored apnea minutes, and draw the model's per minute apnea probability
underneath.

Output: artifacts/apnea_figure.png (styled to match the site, light background).
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from xgboost import XGBClassifier

from src.data.apnea_ecg import ApneaEcgDataset
from src.features import _r_peaks, extract_features

#the site palette (parkhouse.fr design tokens)
BG = "#fafafa"
INK = "#18181b"
INK2 = "#52525b"
ACCENT = "#2563eb"
APNEA = "#ef4444"
BORDER = "#e4e4e7"

RECORD = "a03"          # an apnea patient with clear cyclical episodes
WIN_MIN = (180, 210)    # a 30 minute window (minutes into the recording)


def main():
    ds = ApneaEcgDataset(records=[RECORD])
    ds.ensure_downloaded()
    rec = ds.load_recording(RECORD)
    fs = rec.fs
    ecg = rec.signal[0]

    t0, t1 = WIN_MIN[0] * 60, WIN_MIN[1] * 60
    i0, i1 = int(t0 * fs), int(t1 * fs)
    seg = ecg[i0:i1]

    #instantaneous heart rate across the window
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        peaks = _r_peaks(seg, fs)
    tb = peaks / fs                      # beat times (s, relative to the window)
    rr = np.diff(tb)
    hr = 60.0 / rr
    good = (rr > 0.3) & (rr < 2.0)
    t_hr = (tb[1:][good]) / 60.0 + WIN_MIN[0]   # minutes (absolute)
    hr = hr[good]

    #the true apnea minutes inside the window
    minute_starts = np.arange(WIN_MIN[0], WIN_MIN[1])
    ev = rec.events
    def is_apnea(m):
        s = m * 60.0
        return np.any((ev[:, 0] < s + 60) & (ev[:, 0] + ev[:, 1] > s)) if ev.size else False
    true_lab = np.array([is_apnea(m) for m in minute_starts])

    #model probability per minute
    model = XGBClassifier()
    model.load_model(str(Path("artifacts/baseline_xgb_full.json")))
    feats = []
    for m in minute_starts:
        a, b = int(m * 60 * fs), int((m + 1) * 60 * fs)
        from src.data.base import Epoch
        ep = Epoch(RECORD, ecg[a:b][None, :], rec.channels, fs, 0, m * 60.0)
        feats.append(extract_features(ep))
    prob = model.predict_proba(np.array(feats, dtype=np.float32))[:, 1]

    #plotting
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 12,
        "axes.edgecolor": BORDER, "text.color": INK,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    })
    # exact 2:1 canvas (2040x1020) so the site's object-fit:cover never crops it
    fig, (axh, axp) = plt.subplots(
        2, 1, figsize=(12, 6), sharex=True, dpi=170,
        gridspec_kw={"height_ratios": [2.4, 1], "hspace": 0.14})
    fig.patch.set_facecolor(BG)
    fig.subplots_adjust(top=0.83, bottom=0.16, left=0.075, right=0.975)

    mins = minute_starts
    for ax in (axh, axp):
        ax.set_facecolor(BG)
        for m, lab in zip(mins, true_lab):
            if lab:
                ax.axvspan(m, m + 1, color=APNEA, alpha=0.10, lw=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    axh.plot(t_hr, hr, color=INK, lw=1.3)
    axh.set_ylabel("Heart rate (bpm)")
    axh.set_title("Detecting sleep apnea from a single-lead ECG",
                  loc="left", color=INK, fontsize=15, fontweight="bold", pad=10)
    axh.text(0.0, 1.005,
             "Real overnight recording (PhysioNet Apnea-ECG, record a03)",
             transform=axh.transAxes, color=INK2, fontsize=10.5, va="bottom")

    axp.fill_between(mins + 0.5, prob, step="mid", color=ACCENT, alpha=0.18)
    axp.plot(mins + 0.5, prob, color=ACCENT, lw=1.8, drawstyle="steps-mid")
    axp.axhline(0.5, color=INK2, lw=0.8, ls=(0, (4, 4)))
    axp.set_ylim(0, 1)
    axp.set_ylabel("Model\napnea prob.")
    axp.set_xlabel("Time (minutes)")

    legend = [
        Patch(facecolor=APNEA, alpha=0.18, label="Expert-scored apnea episodes"),
        Patch(facecolor=ACCENT, alpha=0.5, label="Model apnea probability"),
    ]
    fig.legend(handles=legend, loc="lower center", frameon=False,
               fontsize=10.5, ncol=2, bbox_to_anchor=(0.5, 0.005))

    out = Path("artifacts/apnea_figure.png")
    fig.savefig(out, facecolor=BG)  # no tight bbox so the aspect stays exactly 2:1
    print(f"Saved {out}  ({out.stat().st_size // 1024} KB)")
    #quick agreement readout for this window
    pred = (prob > 0.5).astype(int)
    print(f"Window minutes: {len(mins)} | true apnea: {true_lab.sum()} | "
          f"agreement: {(pred == true_lab).mean():.2f}")


if __name__ == "__main__":
    main()
