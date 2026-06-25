# Sleep apnea detection

Detecting sleep apnea and hypopnea events from sleep recordings with a machine
learning model. The dataset i actually want to use is the Human Sleep Project
(HSP), but that needs credentialing, so for now everything runs on the open
PhysioNet Apnea-ECG database. The data loader is swappable so HSP can slot in
later without touching the rest of the pipeline.

## Where it's at

- pipeline runs end to end on PhysioNet Apnea-ECG (open access)
- gradient boosted baseline, cross validated subject wise
- 1D-CNN on raw windows (still to do)
- HSP adapter is written but waiting on dataset access (see below)

### Current baseline

Apnea-ECG, 35 records, 5 fold subject wise GroupKFold:

| metric | value |
|---|---|
| segment AUROC | 0.766 |
| segment AUPRC | 0.656 |
| sensitivity | 0.63 |
| specificity | 0.80 |
| per recording apnea index correlation | 0.56 |
| severity band agreement | 0.60 |

The top features are the heart rate variability ones (std_hr, rmssd, pnn50)
plus ECG amplitude, which makes sense because apnea drives that cyclical
bradycardia/tachycardia pattern.

## Why two datasets

HSP is the one i want long term (26,200 PSG studies / 19,492 patients, with
obstructive, central and mixed apnea, hypopnea and RERA labels). The problem is
its restricted access: you have to get credentialed on bdsp.io, sign a Data Use
Agreement, do the required training and then read from the BDSP S3 access
point, and the raw data cannot be redistributed. That can take a while to come
through, so i build on the open Apnea-ECG and swap the loader once access lands.

### Getting HSP access (todo for me)

1. register and get credentialed at https://bdsp.io
2. sign the HSP v2.0 Data Use Agreement and finish the training
3. set up AWS creds for the access point
   (arn:aws:s3:us-east-1:184438910517:accesspoint/bdsp-psg-access-point/PSG/)
4. sync a few studies locally, then point HspDataset at them

Once i have a sample i need to check the two spots marked CONFIRM in
src/data/hsp.py (the EDF channel names and the annotation CSV column names).

## How it's laid out

The whole pipeline only depends on the ApneaDataset / Recording / Epoch
interface in src/data/base.py. Each data source implements it, so going from
Apnea-ECG to UCD PSG to HSP is a one line change in the training script.

```
src/
  data/
    base.py        # the Epoch / Recording / ApneaDataset interface + epoch labelling
    apnea_ecg.py   # PhysioNet Apnea-ECG loader (open, downloads with wfdb)
    hsp.py         # Human Sleep Project EDF+CSV adapter (restricted, ready to wire)
  features.py      # HRV + ecg derived respiration features for the baseline
  preprocessing.py # build_feature_matrix / build_raw_windows (+ subject groups)
  evaluate.py      # segment metrics + per recording apnea index and severity
scripts/
  download_data.py    # fetch Apnea-ECG
  train_baseline.py   # GroupKFold CV, XGBoost, saves model + metrics to artifacts/
  make_figure.py      # the figure for my site
  export_chart_data.py # exports the chart data json for the site
```

## Running it

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# smoke test on 6 records, then the full run
python -m scripts.train_baseline --quick
python -m scripts.train_baseline --folds 5
```

Everything lands in artifacts/: the cached features, the trained model
(baseline_xgb_full.json) and baseline_results_full.json.

## Some choices that matter

- subject wise splits, so epochs from one patient never end up in both train
  and validation. otherwise the per patient autocorrelation fakes the scores up.
- per recording apnea index, not just per minute accuracy. the clinical output
  is events per hour (basically AHI) and a severity band (normal / mild /
  moderate / severe), so i report the index correlation and the band agreement.
- class imbalance handled with scale_pos_weight rather than resampling, so the
  predicted probabilities stay roughly calibrated.

## Roadmap

1. 1D-CNN on raw ECG windows (src/models/cnn.py), should bump the AUROC.
2. add UCD PSG (open, multi channel) to test the multi channel path before HSP.
3. HSP migration: airflow + effort + SpO2 desaturation features, per event
   scoring instead of per minute, splits by patient across the full cohort.

## Data and licensing

data/ and artifacts/ are gitignored. HSP raw data must never be committed or
shared (BDSP restricted health data license). Apnea-ECG is open (PhysioNet).
