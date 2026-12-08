"""E1 Advanced features: baseline 7 statistics + physiology-based event features.

Every feature is computed from the samples inside one 60-second window only
(window-local, like the provided baseline). No participant- or dataset-level
statistics are used, so extraction can be cached before any split. A failed
calculation returns NaN and the window is kept; imputation is learned inside
each training split.

All parameters below were fixed before any Advanced result was seen
(EXPERIMENT_PLAN.md §4.2). Changing them later must be logged in
RESULTS.md §11.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal as sps

from wesad_starter.data import (
    BVP_HZ, EDA_HZ, EXPECTED_SUBJECTS, METADATA_COLUMNS, load_subject, segment_subject,
)
from wesad_starter.features import BVP_FEATURES, EDA_FEATURES

# ---------------------------------------------------------------- parameters
EDA_SMOOTH_HZ = 1.0          # low-pass to remove sensor noise before decomposition
EDA_TONIC_HZ = 0.05          # tonic (SCL) = low-pass at this cutoff; phasic = smooth - tonic
SCR_MIN_AMPLITUDE = 0.01     # µS, minimum SCR peak prominence on the phasic component
SCR_MIN_DISTANCE_S = 1.0     # s, minimum distance between SCR peaks

BVP_BAND_HZ = (0.5, 8.0)     # band-pass before beat detection
BVP_POLARITY = -1            # detect beats on -BVP (label-free QC 2026-11-30: higher valid-beat ratio)
BEAT_MIN_DISTANCE_S = 0.33   # s, ≈ 180 bpm upper bound
BEAT_PROMINENCE_SD = 0.3     # peak prominence ≥ this × SD of the filtered window
IBI_RANGE_MS = (300.0, 2000.0)
IBI_LOCAL_TOL = 0.20         # reject IBI deviating > 20 % from local median (5 IBIs)
MIN_VALID_IBI = 10           # fewer valid IBIs -> HRV features NaN (window kept)
CARDIAC_BAND_HZ = (0.7, 3.0)

EDA_PHYSIO = (
    "eda_scl_mean", "eda_scl_slope", "eda_scr_rate", "eda_scr_amp_mean",
    "eda_scr_amp_sum", "eda_phasic_auc", "eda_d1_mean", "eda_d1_std", "eda_d1_pos_frac",
)
BVP_PHYSIO = (
    "bvp_hr_mean", "bvp_hr_std", "bvp_sdnn", "bvp_rmssd", "bvp_pnn50",
    "bvp_valid_beat_ratio", "bvp_cardiac_power_ratio", "bvp_dominant_freq",
)
ADV_EDA_FEATURES = (*EDA_FEATURES, *EDA_PHYSIO)
ADV_BVP_FEATURES = (*BVP_FEATURES, *BVP_PHYSIO)
ADV_FEATURE_COLUMNS = (*METADATA_COLUMNS, *ADV_EDA_FEATURES, *ADV_BVP_FEATURES)


def _nan(names) -> dict[str, float]:
    return {n: float("nan") for n in names}


def _slope(values: np.ndarray, fs: float) -> float:
    t = np.arange(values.size) / fs
    t = t - t.mean()
    return float(np.dot(t, values - values.mean()) / np.dot(t, t))


def eda_physio_features(eda: np.ndarray, fs: float = EDA_HZ) -> dict[str, float]:
    x = np.asarray(eda, dtype=float).ravel()
    if x.size < 4 * fs * 10 or not np.isfinite(x).all():
        return _nan(EDA_PHYSIO)
    b, a = sps.butter(2, EDA_SMOOTH_HZ / (fs / 2), btype="low")
    smooth = sps.filtfilt(b, a, x)
    b, a = sps.butter(2, EDA_TONIC_HZ / (fs / 2), btype="low")
    tonic = sps.filtfilt(b, a, smooth)
    phasic = smooth - tonic
    peaks, props = sps.find_peaks(
        phasic, prominence=SCR_MIN_AMPLITUDE, distance=max(1, int(SCR_MIN_DISTANCE_S * fs))
    )
    amps = props["prominences"] if peaks.size else np.array([])
    minutes = x.size / fs / 60.0
    d1 = np.diff(smooth) * fs  # µS / s
    out = {
        "eda_scl_mean": float(tonic.mean()),
        "eda_scl_slope": _slope(tonic, fs),
        "eda_scr_rate": float(peaks.size / minutes),
        "eda_scr_amp_mean": float(amps.mean()) if amps.size else 0.0,
        "eda_scr_amp_sum": float(amps.sum()),
        "eda_phasic_auc": float(np.clip(phasic, 0, None).sum() / fs),
        "eda_d1_mean": float(d1.mean()),
        "eda_d1_std": float(d1.std()),
        "eda_d1_pos_frac": float((d1 > 0).mean()),
    }
    return out if np.isfinite(list(out.values())).all() else _nan(EDA_PHYSIO)


def _clean_ibi(ibi_ms: np.ndarray) -> np.ndarray:
    """Boolean mask of IBIs kept after range and local-median checks."""
    ok = (ibi_ms >= IBI_RANGE_MS[0]) & (ibi_ms <= IBI_RANGE_MS[1])
    if ibi_ms.size >= 3:
        med = pd.Series(ibi_ms).rolling(5, center=True, min_periods=1).median().to_numpy()
        ok &= np.abs(ibi_ms - med) <= IBI_LOCAL_TOL * med
    return ok


def bvp_physio_features(bvp: np.ndarray, fs: float = BVP_HZ) -> dict[str, float]:
    x = np.asarray(bvp, dtype=float).ravel()
    if x.size < fs * 10 or not np.isfinite(x).all():
        return _nan(BVP_PHYSIO)
    out = _nan(BVP_PHYSIO)
    b, a = sps.butter(3, [BVP_BAND_HZ[0] / (fs / 2), BVP_BAND_HZ[1] / (fs / 2)], btype="band")
    y = BVP_POLARITY * sps.filtfilt(b, a, x - x.mean())
    sd = y.std()
    # Spectral features (defined even when beats fail).
    f, pxx = sps.welch(x - x.mean(), fs=fs, nperseg=min(512, x.size))
    band_all = (f >= BVP_BAND_HZ[0]) & (f <= BVP_BAND_HZ[1])
    band_c = (f >= CARDIAC_BAND_HZ[0]) & (f <= CARDIAC_BAND_HZ[1])
    total = pxx[band_all].sum()
    if total > 0:
        out["bvp_cardiac_power_ratio"] = float(pxx[band_c].sum() / total)
        out["bvp_dominant_freq"] = float(f[band_c][np.argmax(pxx[band_c])])
    if sd <= 0:
        out["bvp_valid_beat_ratio"] = 0.0
        return out
    peaks, _ = sps.find_peaks(
        y, distance=max(1, int(BEAT_MIN_DISTANCE_S * fs)), prominence=BEAT_PROMINENCE_SD * sd
    )
    ibi = np.diff(peaks) / fs * 1000.0
    if ibi.size == 0:
        out["bvp_valid_beat_ratio"] = 0.0
        return out
    keep = _clean_ibi(ibi)
    out["bvp_valid_beat_ratio"] = float(keep.mean())
    valid = ibi[keep]
    if valid.size >= MIN_VALID_IBI:
        hr = 60000.0 / valid
        # successive differences only between IBIs that were adjacent and both kept
        adjacent = keep[1:] & keep[:-1]
        sd_diff = np.diff(ibi)[adjacent]
        out.update({
            "bvp_hr_mean": float(hr.mean()),
            "bvp_hr_std": float(hr.std()),
            "bvp_sdnn": float(valid.std(ddof=1)),
            "bvp_rmssd": float(np.sqrt(np.mean(sd_diff ** 2))) if sd_diff.size else float("nan"),
            "bvp_pnn50": float(np.mean(np.abs(sd_diff) > 50.0)) if sd_diff.size else float("nan"),
        })
    return {k: (v if np.isfinite(v) else float("nan")) for k, v in out.items()}


def advanced_subject_features(
    subject: str, eda: np.ndarray, bvp: np.ndarray, labels: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Baseline segmentation (same windows) + physiological features per window.

    Inclusion depends only on signal lengths and labels, so a noisy BVP yields
    the same window_id list; callers assert this (RQ2).
    """
    manifest, base = segment_subject(subject, eda, bvp, labels)
    eda = np.asarray(eda, dtype=float).ravel()
    bvp = np.asarray(bvp, dtype=float).ravel()
    rows = []
    for start in base["start_s"].to_numpy():
        s = int(start)
        e_piece = eda[s * EDA_HZ:(s + 60) * EDA_HZ]
        b_piece = bvp[s * BVP_HZ:(s + 60) * BVP_HZ]
        rows.append({**eda_physio_features(e_piece), **bvp_physio_features(b_piece)})
    physio = pd.DataFrame(rows, index=base.index, columns=[*EDA_PHYSIO, *BVP_PHYSIO])
    features = pd.concat([base, physio], axis=1).loc[:, list(ADV_FEATURE_COLUMNS)]
    return manifest, features


def build_advanced_tables(root: Path, subjects=EXPECTED_SUBJECTS, bvp_transform=None):
    """Load one participant at a time. ``bvp_transform(subject, bvp) -> bvp`` (RQ2)."""
    manifests, tables = [], []
    for subject in subjects:
        print(f"[features_adv] {subject}", file=sys.stderr, flush=True)
        data = load_subject(Path(root), subject)
        wrist = data["signal"]["wrist"]
        bvp = wrist["BVP"] if bvp_transform is None else bvp_transform(subject, wrist["BVP"])
        m, f = advanced_subject_features(subject, wrist["EDA"], bvp, data["label"])
        manifests.append(m)
        tables.append(f)
        del data, wrist, bvp
    return pd.concat(manifests, ignore_index=True), pd.concat(tables, ignore_index=True)
