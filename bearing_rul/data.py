"""Data loading for IMS and XJTU-SY bearing run-to-failure datasets.

Produces one scalar degradation feature (default RMS) per snapshot file,
which is the 1-D degradation trend fed to the R-DAE.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

# Column index of each bearing's *vertical* channel inside an IMS snapshot
# file (8 tab-separated columns: 4 bearings x vertical/horizontal, paired per
# bearing: col 0/1 = bearing #1, 2/3 = #2, 4/5 = #3, 6/7 = #4).
IMS_COL = {"1-3": 4, "1-4": 6, "2-1": 2, "3-3": 4}
# Relative path (under <root>/Dataset/XJTU-SY_Bearing_Datasets/) of each
# XJTU-SY bearing used in the paper's case studies.
XJTU_REL = {
    "1-3": "35Hz12kN/Bearing1_3",
    "2-3": "37.5Hz11kN/Bearing2_3",
    "3-2": "40Hz10kN/Bearing3_2",
}


def list_files(dataset: str, root: str, bearing: str):
    """Return ordered snapshot files for a bearing."""
    root = Path(root)
    if dataset == "ims":
        # IMS: files are timestamps 2003.10.22.12.06.24
        files = sorted(p for p in root.iterdir() if re.match(r"\d{4}\.", p.name))
        return files
    # XJTU-SY: <root>/Dataset/XJTU-SY_Bearing_Datasets/<cond>/BearingN_M/*.csv
    base = root / "Dataset" / "XJTU-SY_Bearing_Datasets" / XJTU_REL[bearing]
    return sorted(base.glob("*.csv"), key=lambda p: int(p.stem))


def read_signal(dataset: str, path: Path, bearing: str) -> np.ndarray:
    """Read one snapshot file and return the bearing's vibration channel."""
    if dataset == "ims":
        return np.loadtxt(path, usecols=IMS_COL[bearing], ndmin=1)
    # XJTU-SY CSV: header then Horizontal_vibration_signals,Vertical_vibration_signals
    return np.loadtxt(path, delimiter=",", skiprows=1, usecols=0, ndmin=1)


def add_white_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Add Gaussian white noise at the given SNR (dB)."""
    sig_power = np.mean(x ** 2) + 1e-12
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    return x + rng.normal(0.0, np.sqrt(noise_power), x.shape)


def feature_of(x: np.ndarray, name: str = "rms") -> float:
    """Scalar degradation feature for one snapshot."""
    c = x - x.mean()
    if name == "rms":
        return float(np.sqrt(np.mean(c ** 2)))
    if name == "peak":
        return float(np.abs(c).max())
    if name == "p2p":
        return float(np.ptp(x))
    if name == "kurtosis":
        m2 = np.mean(c ** 2) + 1e-12
        return float(np.mean(c ** 4) / (m2 * m2))
    raise ValueError(f"unknown feature {name}")


def load_trend(dataset, root, bearing, feature="rms", snr_db=None, cache_dir=None):
    """Load (or cache) the per-file degradation trend for a bearing.

    Returns a 1-D numpy array: one feature value per snapshot file, in time
    order.  Optionally adds white noise at ``snr_db`` for the robustness test.
    """
    cache_dir = Path(cache_dir or ".") / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = snr_db if snr_db is not None else "clean"
    cache = cache_dir / f"{dataset}_{bearing}_{feature}_snr{tag}.npy"
    if cache.exists():
        return np.load(cache)

    files = list_files(dataset, root, bearing)
    if not files:
        raise SystemExit(f"No snapshot files found for {dataset}/{bearing} under {root}")

    rng = np.random.default_rng(0)
    vals = []
    for f in files:
        x = read_signal(dataset, f, bearing)
        if snr_db is not None:
            x = add_white_noise(x, snr_db, rng)
        vals.append(feature_of(x, feature))
    trend = np.asarray(vals, dtype=np.float64)
    np.save(cache, trend)
    return trend
