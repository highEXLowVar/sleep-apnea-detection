"""Downloading the open PhysioNet Apnea-ECG database into data/apnea-ecg/.

Usage:
    python -m scripts.download_data            # full release set (35 records)
    python -m scripts.download_data --quick    # first 6 records, for a smoke test
"""
from __future__ import annotations

import argparse

from src.data.apnea_ecg import RELEASE_RECORDS, ApneaEcgDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="download only the first 6 records")
    args = ap.parse_args()

    records = RELEASE_RECORDS[:6] if args.quick else RELEASE_RECORDS
    ds = ApneaEcgDataset(records=records)
    print(f"Downloading {len(records)} records to {ds.data_dir} ...")
    ds.ensure_downloaded()
    print("Done.")


if __name__ == "__main__":
    main()
