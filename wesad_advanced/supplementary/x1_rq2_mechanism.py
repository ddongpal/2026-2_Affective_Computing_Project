"""X1 (exploratory, not used for RQ verdicts): why does BVP collapse under noise in RQ2?

(a) Feature shift: medians/IQR of BVP features per noise level x condition,
    from the cached RQ2 features. With --data-root, the RQ2 noise is
    regenerated with the same seed rule and IBIs are re-detected with the
    exact core.features parameters to measure the share of short (<400 ms)
    kept IBIs. The recomputed HR is asserted to equal the stored feature.
(b) Floor-normalised drop: (F1_clean - F1_noisy) / (F1_clean - F1_floor),
    F1_floor = Macro-F1 when every window is predicted Stress.

    python -m wesad_advanced.supplementary.x1_rq2_mechanism [--data-root WESAD] [--plot]
Outputs: results/x1_rq2_mechanism/ (+ report_values.csv; --plot: fig_hr_shift.png)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import signal as sps

from wesad_starter.data import BVP_HZ, EXPECTED_SUBJECTS, load_subject

from ..analysis.rq2 import LEVELS, R, seed_for
from ..core import features as fa
from ..utils.report import ReportValues
from ..utils.stats import floor_f1, holm, paired_summary

FEATS = ["bvp_hr_mean", "bvp_sdnn", "bvp_rmssd", "bvp_valid_beat_ratio",
         "bvp_cardiac_power_ratio", "bvp_std", "bvp_iqr"]
COND = {1: "Baseline", 2: "Stress", 3: "Amusement"}
LEVEL_ORDER = ["clean", "weak", "strong"]
FAMILIES = ["baseline_lr", "advanced", "abl_lr_physio", "abl_gbm_base"]
SHORT_IBI_MS = 400.0


def kept_ibis(piece: np.ndarray, fs: int = BVP_HZ) -> np.ndarray:
    """Kept IBIs (ms) using exactly the detector of core.features.bvp_physio_features."""
    x = np.asarray(piece, dtype=float).ravel()
    b, a = sps.butter(3, [fa.BVP_BAND_HZ[0] / (fs / 2), fa.BVP_BAND_HZ[1] / (fs / 2)], btype="band")
    y = fa.BVP_POLARITY * sps.filtfilt(b, a, x - x.mean())
    if y.std() <= 0:
        return np.array([])
    peaks, _ = sps.find_peaks(y, distance=max(1, int(fa.BEAT_MIN_DISTANCE_S * fs)),
                              prominence=fa.BEAT_PROMINENCE_SD * y.std())
    ibi = np.diff(peaks) / fs * 1000.0
    return ibi[fa._clean_ibi(ibi)] if ibi.size else ibi


def ibi_job(root: Path, subject: str, idx: int, windows: pd.DataFrame) -> list[dict]:
    data = load_subject(root, subject)
    bvp = np.asarray(data["signal"]["wrist"]["BVP"], dtype=float).ravel()
    sd = float(np.std(bvp))
    runs = [("clean", 0, bvp)]
    for level, (name, snr) in LEVELS.items():
        for rep in range(R):
            rng = np.random.default_rng(seed_for(level, idx, rep))
            runs.append((name, rep, bvp + rng.normal(0.0, sd / 10 ** (snr / 20), size=bvp.size)))
    rows = []
    for name, rep, sig in runs:
        for w in windows.itertuples(index=False):
            s = int(w.start_s)
            ibi = kept_ibis(sig[s * BVP_HZ:(s + 60) * BVP_HZ])
            hr = float(np.mean(60000.0 / ibi)) if ibi.size >= fa.MIN_VALID_IBI else np.nan
            rows.append({"noise_level": name, "rep": rep, "subject": subject, "window_id": w.window_id,
                         "original_condition": w.original_condition, "n_kept_ibi": ibi.size,
                         "short_ibi_fraction": float((ibi < SHORT_IBI_MS).mean()) if ibi.size else np.nan,
                         "hr_recomputed": hr})
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None, help="needed only for the short-IBI analysis")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--plot", action="store_true", help="also save the HR-shift figure")
    args = ap.parse_args(argv)
    out = args.results / "x1_rq2_mechanism"
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- (a) feature shift
    feats = pd.read_csv(args.results / "rq2" / "features_noise.csv")
    clean = pd.read_csv(args.results / "advanced" / "features_adv.csv").assign(noise_level="clean", rep=0)
    if not (feats.noise_level == "clean").any():
        feats = pd.concat([clean, feats], ignore_index=True)
    feats["condition"] = feats["original_condition"].map(COND)
    rows = []
    for (lvl, cond), g in feats.groupby(["noise_level", "condition"]):
        for f in FEATS:
            x = g[f]
            rows.append({"noise_level": lvl, "condition": cond, "feature": f, "n": int(x.notna().sum()),
                         "nan_rate": float(x.isna().mean()), "median": x.median(),
                         "q25": x.quantile(0.25), "q75": x.quantile(0.75)})
    shift = pd.DataFrame(rows)
    shift["noise_level"] = pd.Categorical(shift["noise_level"], LEVEL_ORDER, ordered=True)
    shift = shift.sort_values(["feature", "noise_level", "condition"])
    shift.to_csv(out / "feature_shift.csv", index=False)
    hr = shift[shift.feature == "bvp_hr_mean"].pivot(index="noise_level", columns="condition", values="median")
    clean_stress_hr = hr.loc["clean", "Stress"]
    print("median HR (bpm):\n", hr.round(1).to_string())
    print(f"mechanism check: noisy Baseline/Amusement HR >= clean Stress HR ({clean_stress_hr:.1f}):",
          {lvl: bool(min(hr.loc[lvl, "Baseline"], hr.loc[lvl, "Amusement"]) >= clean_stress_hr)
           for lvl in ("weak", "strong")})

    if args.data_root is not None:
        win = clean[["subject", "window_id", "start_s", "original_condition"]]
        parts = Parallel(n_jobs=len(EXPECTED_SUBJECTS))(
            delayed(ibi_job)(args.data_root, s, i, win[win.subject == s]) for i, s in enumerate(EXPECTED_SUBJECTS))
        ibi = pd.DataFrame([r for p in parts for r in p])
        # the regenerated noise / detector must reproduce the stored RQ2 HR feature exactly
        ref = feats.set_index(["noise_level", "rep", "window_id"])["bvp_hr_mean"]
        chk = ibi.set_index(["noise_level", "rep", "window_id"])["hr_recomputed"]
        assert np.allclose(chk.values, ref.loc[chk.index].values, rtol=0, atol=1e-9, equal_nan=True), \
            "regenerated IBIs do not reproduce the RQ2 features"
        ibi["condition"] = ibi["original_condition"].map(COND)
        short = ibi.groupby(["noise_level", "condition"]).agg(
            short_ibi_fraction_median=("short_ibi_fraction", "median"),
            short_ibi_fraction_mean=("short_ibi_fraction", "mean"),
            n_kept_ibi_median=("n_kept_ibi", "median")).reset_index()
        short.to_csv(out / "ibi_short_fraction.csv", index=False)
        print("check: regenerated noise reproduces stored HR (atol 1e-9)\n", short.round(3).to_string(index=False))

    # ---------------- (b) floor-normalised drop
    e2 = pd.read_csv(args.results / "compare" / "predictions.csv")
    counts = e2[(e2.model_family == "advanced") & (e2.input_mode == "eda")].groupby("subject")["y_true"].agg(["size", "sum"])
    floor = {s: floor_f1(int(r["size"]), int(r["sum"])) for s, r in counts.iterrows()}
    pm = pd.read_csv(args.results / "rq2" / "participant_metrics_noise.csv")
    stress_rate = pd.read_csv(args.results / "rq2" / "predictions_noise.csv").groupby(
        ["model_family", "noise_level", "input_mode", "subject"])["y_pred"].mean().rename("stress_pred_rate")
    wide = pm.pivot_table(index="subject", columns=["model_family", "noise_level", "input_mode"], values="macro_f1")
    rows = []
    for fam in FAMILIES:
        for lvl in ("weak", "strong"):
            for mode in ("bvp", "feature_fusion", "prediction_fusion"):
                for s in wide.index:
                    c, n = wide.loc[s, (fam, "clean", mode)], wide.loc[s, (fam, lvl, mode)]
                    room = c - floor[s]
                    rows.append({"model_family": fam, "noise_level": lvl, "input_mode": mode, "subject": s,
                                 "f1_clean": c, "f1_noisy": n, "f1_floor": floor[s], "raw_drop": c - n,
                                 "norm_drop": (c - n) / room if room > 0 else np.nan,
                                 "excluded_no_room": bool(room <= 0),
                                 "stress_pred_rate": stress_rate.loc[(fam, lvl, mode, s)]})
    nd = pd.DataFrame(rows)
    nd.to_csv(out / "normalized_drop.csv", index=False)
    summ = nd.groupby(["model_family", "noise_level", "input_mode"]).agg(
        raw_drop_mean=("raw_drop", "mean"), norm_drop_mean=("norm_drop", "mean"),
        norm_drop_sd=("norm_drop", "std"), n_excluded=("excluded_no_room", "sum"),
        stress_pred_rate=("stress_pred_rate", "mean")).reset_index()
    summ.to_csv(out / "normalized_drop_summary.csv", index=False)

    rows = []
    for lvl in ("weak", "strong"):
        for mode in ("bvp", "feature_fusion", "prediction_fusion"):
            g = nd[nd.input_mode == mode].pivot_table(index="subject", columns=["model_family", "noise_level"],
                                                       values="norm_drop")
            d = (g[("advanced", lvl)] - g[("baseline_lr", lvl)]).dropna()
            rows.append({"contrast": "norm_drop advanced - baseline_lr", "noise_level": lvl,
                         "input_mode": mode, **paired_summary(d)})
    C = pd.DataFrame(rows)
    C["wilcoxon_p_holm"] = holm(C["wilcoxon_p"].values)
    C.to_csv(out / "normalized_drop_contrast.csv", index=False)
    print(summ.round(3).to_string(index=False))
    print(C[["noise_level", "input_mode", "n", "mean_delta", "n_improved", "n_worse", "wilcoxon_p"]].round(3).to_string(index=False))

    rv = ReportValues()
    for r in shift[shift.condition.isin(["Baseline", "Stress"])].itertuples():
        rv.add("§7 X1 / §8 / Table A.2", f"{r.feature} median [{r.noise_level}, {r.condition}]", r.median)
    short_path = out / "ibi_short_fraction.csv"
    if short_path.is_file():
        for r in pd.read_csv(short_path).itertuples():
            rv.add("§7 X1", f"short IBI (<400 ms) fraction mean [{r.noise_level}, {r.condition}]",
                   r.short_ibi_fraction_mean)
    for r in summ[summ.model_family.isin(["advanced", "baseline_lr"])].itertuples():
        rv.add("Table A.1", f"{r.model_family} {r.noise_level} [{r.input_mode}] floor-normalised drop mean", r.norm_drop_mean)
    for r in C.itertuples():
        rv.add("§6.2", f"{r.contrast} {r.noise_level} [{r.input_mode}] n_improved (advanced dropped more)", r.n_improved)
    rv.write(out)
    if args.plot:
        plot(feats, clean_stress_hr, out)


def plot(feats: pd.DataFrame, clean_stress_hr: float, out: Path) -> None:
    """HR and valid-beat ratio by noise level and condition (not a report figure)."""
    from ..utils.plotting import pyplot, save
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, f, lab in zip(axes, ("bvp_hr_mean", "bvp_valid_beat_ratio"), ("HR (bpm)", "valid-beat ratio")):
        data, pos, ticks = [], [], []
        for i, lvl in enumerate(LEVEL_ORDER):
            for j, cond in enumerate(COND.values()):
                data.append(feats.loc[(feats.noise_level == lvl) & (feats.condition == cond), f].dropna())
                pos.append(i * 4 + j)
            ticks.append(i * 4 + 1)
        bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=False)
        for k, box in enumerate(bp["boxes"]):
            box.set_facecolor(["#4C78A8", "#E45756", "#72B7B2"][k % 3])
        ax.set_xticks(ticks, ["clean", "10 dB", "0 dB"])
        ax.set_ylabel(lab)
    axes[0].axhline(clean_stress_hr, ls="--", c="k", lw=0.8)
    axes[0].legend(bp["boxes"][:3], list(COND.values()), fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, out, "fig_hr_shift", report=False)


if __name__ == "__main__":
    main()
