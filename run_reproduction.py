"""Convenience entry point: run the full R-DAE + improved FCM reproduction.

Presets match the paper's case-study bearings:

  IMS  (root = Bearing DataSet/IMS/1st_test, 2nd_test, ...)
      1-3, 1-4   (Set #1)
      2-1        (Set #2)
      3-3        (Set #3)

  XJTU-SY (root = Bearing DataSet/XJTU-SY Data set)
      1-3  (35 Hz / 12 kN)
      2-3  (37.5 Hz / 11 kN)
      3-2  (40 Hz / 10 kN)

Each run saves figures + results.json under results/.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "bearing_rul"))

from pipeline import run

REPO = Path(__file__).resolve().parent

IMS_1ST = REPO / "Bearing DataSet" / "IMS" / "1st_test"
IMS_2ND = REPO / "Bearing DataSet" / "IMS" / "2nd_test"
# 3rd_test has subfolders; adjust --root to the folder containing timestamp files.
XJTU = REPO / "Bearing DataSet" / "XJTU-SY Data set"

CONFIGS = [
    # (dataset, root, bearing)
    ("ims", str(IMS_1ST), "1-3"),
    ("ims", str(IMS_1ST), "1-4"),
    ("ims", str(IMS_2ND), "2-1"),
    # 3-3 lives under 3rd_test/<subdir>; point --root at the folder with the
    # timestamp files and use bearing "3-3".
    ("xjtu", str(XJTU), "1-3"),
    ("xjtu", str(XJTU), "2-3"),
    ("xjtu", str(XJTU), "3-2"),
]


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--all", action="store_true",
                   help="run every preset config above")
    p.add_argument("--dataset", choices=["ims", "xjtu"])
    p.add_argument("--root")
    p.add_argument("--bearing")
    p.add_argument("--snr", type=float, default=None,
                   help="robustness: white-noise SNR in dB (0 or -6)")
    p.add_argument("--epochs-rdae", type=int, default=30)
    p.add_argument("--epochs-fc", type=int, default=20)
    p.add_argument("--batch", type=int, default=56)
    a = p.parse_args()

    if a.all:
        for ds, root, brg in CONFIGS:
            run(ds, root, brg, snr_db=a.snr,
                epochs_rdae=a.epochs_rdae, epochs_fc=a.epochs_fc,
                batch_size=a.batch)
    else:
        if not (a.dataset and a.root and a.bearing):
            p.error("--dataset/--root/--bearing required unless --all")
        run(a.dataset, a.root, a.bearing, snr_db=a.snr,
            epochs_rdae=a.epochs_rdae, epochs_fc=a.epochs_fc,
            batch_size=a.batch)


if __name__ == "__main__":
    main()
