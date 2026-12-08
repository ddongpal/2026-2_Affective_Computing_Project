"""E4 / RQ2: additive Gaussian noise on the raw wrist BVP (scenario A; report §6.2, Table 8, Fig. 4).

Noise is added to the whole 64 Hz BVP recording of the evaluated participant,
then windows are re-segmented and all (baseline + Advanced) features are
recomputed. Predictions use the E2 fold models saved in results/<family>/models
(trained on clean signals; no retraining). EDA is untouched, so EDA results
must equal E2 exactly. Needs the fold models of ``wesad_advanced.core.train``;
the raw data are needed only when the noisy-feature cache is missing.

    python -m wesad_advanced.analysis.rq2 [--data-root "$WESAD_ROOT"] [--recompute] [--plot]
Outputs: results/rq2/ (+ report_values.csv; --plot: fig_rq2_noise.{pdf,png})
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from wesad_starter.data import EXPECTED_SUBJECTS, load_subject
from wesad_starter.evaluation import INPUT_MODES, THRESHOLD

from ..core.features import advanced_subject_features
from ..core.models import FAMILIES, TRAINED_MODES, macro_f1, positive_proba
from ..utils.report import ReportValues
from ..utils.stats import floor_f1, holm, paired_summary

LEVELS = {1: ("weak", 10.0), 2: ("strong", 0.0)}  # level -> (name, SNR dB)
R = 5
RUN_FAMILIES = ["baseline_lr", "advanced", "abl_lr_physio", "abl_gbm_base"]


def seed_for(level: int, subject_index: int, rep: int) -> int:
    return 2026 + 100 * level + subject_index + 1000 * rep


def subject_job(root: Path, subject: str, subject_index: int, clean_ids: list[str]) -> pd.DataFrame:
    data = load_subject(root, subject)
    eda = data["signal"]["wrist"]["EDA"]
    bvp = np.asarray(data["signal"]["wrist"]["BVP"], dtype=float).ravel()
    labels = data["label"]
    sd = float(np.std(bvp))
    out = []
    for level, (name, snr) in LEVELS.items():
        sigma = sd / 10 ** (snr / 20)
        for rep in range(R):
            seed = seed_for(level, subject_index, rep)
            noisy = bvp + np.random.default_rng(seed).normal(0.0, sigma, size=bvp.size)
            _, feats = advanced_subject_features(subject, eda, noisy, labels)
            assert feats["window_id"].tolist() == clean_ids, f"{subject}: window ids changed"
            feats.insert(0, "rep", rep)
            feats.insert(0, "seed", seed)
            feats.insert(0, "sigma", sigma)
            feats.insert(0, "snr_db", snr)
            feats.insert(0, "noise_level", name)
            out.append(feats)
    return pd.concat(out, ignore_index=True)


def predict(fam_name: str, results: Path, feats: pd.DataFrame) -> pd.DataFrame:
    fam = FAMILIES[fam_name]
    rows = []
    for s, g in feats.groupby("subject", sort=False):
        probs = {}
        for mode in TRAINED_MODES:
            pipe = joblib.load(results / fam_name / "models" / f"{s}_{mode}.joblib")
            probs[mode] = positive_proba(pipe, g[fam.columns(mode)])
        probs["prediction_fusion"] = (probs["eda"] + probs["bvp"]) / 2
        for mode in INPUT_MODES:
            r = g[["noise_level", "snr_db", "rep", "seed", "subject", "window_id", "start_s", "end_s",
                   "original_condition", "y_true"]].copy()
            r["model_family"], r["input_mode"], r["outer_test_subject"] = fam_name, mode, s
            r["p_stress"] = probs[mode]
            r["decision_threshold"] = THRESHOLD
            r["y_pred"] = (probs[mode] >= THRESHOLD).astype(int)
            rows.append(r)
    return pd.concat(rows, ignore_index=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None, help="needed only without the feature cache")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--recompute", action="store_true", help="ignore cached noisy features")
    ap.add_argument("--plot", action="store_true", help="also save the report figure")
    args = ap.parse_args(argv)
    out = args.results / "rq2"
    out.mkdir(parents=True, exist_ok=True)
    clean = pd.read_csv(args.results / "advanced" / "features_adv.csv")
    clean.insert(0, "rep", 0); clean.insert(0, "seed", -1); clean.insert(0, "sigma", 0.0)
    clean.insert(0, "snr_db", np.inf); clean.insert(0, "noise_level", "clean")
    subjects = list(EXPECTED_SUBJECTS)
    (out / "noise_config.json").write_text(json.dumps({
        "noise_type": "additive white Gaussian on raw wrist BVP (64 Hz), whole recording",
        "levels": {v[0]: {"snr_db": v[1]} for v in LEVELS.values()},
        "sigma_definition": "std(BVP of the participant's whole recording) / 10**(SNR/20)",
        "applied_to": "evaluated (outer test) participant only",
        "scenario": "A: models trained on clean signals in E2, no retraining",
        "feature_recomputation": "re-segment with segment_subject, recompute baseline 7 + physiological features",
        "missing_values": "median imputation learned on the training fold (inside saved pipelines)",
        "eda": "untouched (sanity check: identical to E2)",
        "seed_rule": "2026 + 100*level + subject_index + 1000*rep  (level weak=1, strong=2; subject_index 0..14 in EXPECTED_SUBJECTS order)",
        "repetitions": R, "subjects": subjects,
    }, indent=2))
    cache = out / "features_noise.csv"
    if cache.is_file() and not args.recompute:
        feats = pd.read_csv(cache)
        feats["snr_db"] = feats["snr_db"].astype(float)
        feats = pd.concat([clean, feats[feats.noise_level != "clean"]], ignore_index=True)
    else:
        if args.data_root is None:
            raise SystemExit(f"{cache} missing (or --recompute); pass --data-root")
        noisy = Parallel(n_jobs=15)(
            delayed(subject_job)(args.data_root, s, i, clean.loc[clean.subject == s, "window_id"].tolist())
            for i, s in enumerate(subjects))
        feats = pd.concat([clean] + noisy, ignore_index=True)
        feats.to_csv(cache, index=False)

    preds = pd.concat([predict(f, args.results, feats) for f in RUN_FAMILIES], ignore_index=True)
    preds.to_csv(out / "predictions_noise.csv", index=False)

    # Sanity checks against E2
    e2 = pd.read_csv(args.results / "compare" / "predictions.csv")
    eda_cols = [c for c in feats.columns if c.startswith("eda_")]
    ref_eda = feats[feats.noise_level == "clean"].set_index("window_id")[eda_cols]
    for (lvl, rep), g in feats[feats.noise_level != "clean"].groupby(["noise_level", "rep"]):
        assert np.array_equal(g.set_index("window_id")[eda_cols].values, ref_eda.loc[g.window_id].values)
    max_eda_diff = 0.0
    for fam in RUN_FAMILIES:
        ref = e2[e2.model_family == fam].set_index(["input_mode", "window_id"])["p_stress"]
        c = preds[(preds.model_family == fam) & (preds.noise_level == "clean")].set_index(["input_mode", "window_id"])["p_stress"]
        assert np.allclose(c.loc[ref.index], ref, atol=1e-12), f"{fam}: clean != E2"
        clean_eda = c.loc["eda"]
        for lvl in ("weak", "strong"):
            for rep in range(R):
                e = preds[(preds.model_family == fam) & (preds.noise_level == lvl) & (preds.rep == rep)
                          & (preds.input_mode == "eda")].set_index("window_id")["p_stress"]
                # exact equality with the clean run of the same process (CSV parsing of E2
                # probabilities is not bit-exact, so E2 itself is compared with atol 1e-12 above)
                diff = np.abs(e.values - clean_eda.loc[e.index].values).max()
                max_eda_diff = max(max_eda_diff, diff)
                yp = preds[(preds.model_family == fam) & (preds.noise_level == lvl) & (preds.rep == rep)
                           & (preds.input_mode == "eda")].set_index("window_id")["y_pred"]
                assert diff < 1e-12 and (yp.values == (clean_eda.loc[yp.index].values >= THRESHOLD)).all(), \
                    f"{fam}: EDA changed"
    print(f"sanity: clean == E2 (atol 1e-12); EDA under noise identical up to float rounding "
          f"(max |dp| = {max_eda_diff:.1e}, all y_pred equal; EDA features bit-identical)")

    pm = preds.groupby(["model_family", "noise_level", "rep", "input_mode", "subject"]).apply(
        lambda g: macro_f1(g["y_true"], g["y_pred"]), include_groups=False).rename("macro_f1").reset_index()
    pm.to_csv(out / "participant_metrics_noise_by_rep.csv", index=False)
    per = pm.groupby(["model_family", "noise_level", "input_mode", "subject"])["macro_f1"].mean().reset_index()
    per.to_csv(out / "participant_metrics_noise.csv", index=False)
    summ = per.groupby(["model_family", "noise_level", "input_mode"])["macro_f1"].agg(["mean", "std"]).reset_index()
    summ.to_csv(out / "rq2_summary.csv", index=False)

    wide = per.pivot_table(index="subject", columns=["model_family", "noise_level", "input_mode"], values="macro_f1")
    rows = []
    for fam in RUN_FAMILIES:
        for lvl in ("weak", "strong"):
            for mode in INPUT_MODES:
                rows.append({"model_family": fam, "noise_level": lvl, "contrast": f"drop {mode}",
                             **paired_summary(wide[(fam, "clean", mode)] - wide[(fam, lvl, mode)])})
            for fus in ("feature_fusion", "prediction_fusion"):
                rows.append({"model_family": fam, "noise_level": lvl, "contrast": f"{fus} - eda",
                             **paired_summary(wide[(fam, lvl, fus)] - wide[(fam, lvl, "eda")])})
            dff = wide[(fam, "clean", "feature_fusion")] - wide[(fam, lvl, "feature_fusion")]
            dpf = wide[(fam, "clean", "prediction_fusion")] - wide[(fam, lvl, "prediction_fusion")]
            rows.append({"model_family": fam, "noise_level": lvl, "contrast": "drop PF - drop FF",
                         **paired_summary(dpf - dff)})
        for lvl in ("weak", "strong"):
            d_adv = wide[("advanced", "clean", "bvp")] - wide[("advanced", lvl, "bvp")]
            d_base = wide[("baseline_lr", "clean", "bvp")] - wide[("baseline_lr", lvl, "bvp")]
            if fam == "advanced":
                rows.append({"model_family": "advanced_vs_baseline", "noise_level": lvl,
                             "contrast": "BVP drop advanced - BVP drop baseline", **paired_summary(d_adv - d_base)})
    C = pd.DataFrame(rows)
    C["wilcoxon_p_holm"] = C.groupby("model_family")["wilcoxon_p"].transform(lambda s: holm(s.values))
    C.to_csv(out / "rq2_contrasts.csv", index=False)

    q = feats.assign(any_bvp_nan=feats.filter(like="bvp_").isna().any(axis=1))
    qual = q.groupby("noise_level").agg(
        bvp_feature_nan_rate=("bvp_hr_mean", lambda s: s.isna().mean()),
        any_bvp_feature_nan=("any_bvp_nan", "mean"),
        valid_beat_median=("bvp_valid_beat_ratio", "median"),
        valid_beat_q25=("bvp_valid_beat_ratio", lambda s: s.quantile(0.25)),
        valid_beat_q75=("bvp_valid_beat_ratio", lambda s: s.quantile(0.75))).reset_index()
    qual.to_csv(out / "bvp_quality.csv", index=False)
    print(summ.pivot_table(index=["model_family", "noise_level"], columns="input_mode", values="mean").round(3).to_string())
    print(C[["model_family", "noise_level", "contrast", "mean_delta", "n_improved", "n_worse", "wilcoxon_p"]].round(3).to_string(index=False))
    print(qual.round(3).to_string(index=False))

    floor = all_stress_floor(e2)
    report_values(summ, wide, C, preds, floor).write(out)
    if args.plot:
        plot(summ, floor, out)


def all_stress_floor(e2: pd.DataFrame) -> float:
    """Mean over participants of the Macro-F1 obtained by predicting every window as Stress."""
    counts = e2[(e2.model_family == "advanced") & (e2.input_mode == "eda")].groupby("subject")["y_true"].agg(["size", "sum"])
    return float(np.mean([floor_f1(int(r["size"]), int(r["sum"])) for _, r in counts.iterrows()]))


def report_values(summ, wide, C, preds, floor) -> ReportValues:
    rv = ReportValues()
    rv.add("Table 8", "all-Stress floor (participant mean Macro-F1)", floor)
    s = summ.set_index(["model_family", "noise_level", "input_mode"])
    for fam in ("baseline_lr", "advanced"):
        for lvl in ("clean", "weak", "strong"):
            for mode in INPUT_MODES:
                rv.add("Table 8", f"{fam} {lvl} [{mode}] mean", s.loc[(fam, lvl, mode), "mean"])
                rv.add("Table A.1", f"{fam} {lvl} [{mode}] sd", s.loc[(fam, lvl, mode), "std"])
            for fus in ("feature_fusion", "prediction_fusion"):
                rv.add("Table 8", f"{fam} {lvl} {fus} - eda mean",
                       (wide[(fam, lvl, fus)] - wide[(fam, lvl, "eda")]).mean())
    c = C.set_index(["model_family", "noise_level", "contrast"])
    for fam in ("baseline_lr", "advanced"):
        for lvl in ("weak", "strong"):
            rv.add("Table A.1", f"{fam} {lvl} drop bvp mean", c.loc[(fam, lvl, "drop bvp"), "mean_delta"])
            r = c.loc[(fam, lvl, "drop PF - drop FF")]
            rv.add("Table A.1", f"{fam} {lvl} drop PF - drop FF mean", r["mean_delta"])
            rv.add("Table A.1", f"{fam} {lvl} drop PF - drop FF n_improved (PF dropped more)", r["n_improved"])
            rv.add("Table A.1", f"{fam} {lvl} drop PF - drop FF n_worse (PF dropped less)", r["n_worse"])
    # §6.2 / Table A.1: at 0 dB, where are the Advanced PF probabilities of the Non-stress windows it got right?
    a = preds[(preds.model_family == "advanced") & (preds.noise_level == "strong")]
    w = a.pivot_table(index=["rep", "window_id"], columns="input_mode", values="p_stress").join(
        a[a.input_mode == "eda"].set_index(["rep", "window_id"])["y_true"])
    ns = w[w.y_true == 0]
    hit = ns[ns.prediction_fusion < THRESHOLD]
    ref = "§6.2 / Table A.1"
    rv.add(ref, "advanced 0 dB: Non-stress windows (x5 reps)", len(ns))
    rv.add(ref, "advanced 0 dB: Non-stress windows correct under PF (x5 reps)", len(hit))
    rv.add(ref, "advanced 0 dB: PF prob of correct Non-stress windows, 10th percentile", hit.prediction_fusion.quantile(0.1))
    rv.add(ref, "advanced 0 dB: PF prob of correct Non-stress windows, 90th percentile", hit.prediction_fusion.quantile(0.9))
    rv.add(ref, "advanced 0 dB: BVP prob median, correct Non-stress windows", hit.bvp.median())
    rv.add(ref, "advanced 0 dB: BVP prob median, all Non-stress windows", ns.bvp.median())
    return rv


def plot(summ: pd.DataFrame, floor: float, out: Path) -> None:
    """Report Fig. 4: mean Macro-F1 by BVP noise level."""
    from ..utils import plotting as P
    levels = ["clean", "weak", "strong"]
    with P.report_style() as plt:
        fig, axes = plt.subplots(1, 2, figsize=(P.COL_W, 2.4), sharey=True)
        for ax, fam in zip(axes, ["baseline_lr", "advanced"]):
            for mode in P.MODES:
                g = summ[(summ.model_family == fam) & (summ.input_mode == mode)].set_index("noise_level").loc[levels]
                ax.plot(range(3), g["mean"], "-o", color=P.MODE_COLOR[mode], lw=1.5, ms=4.5, mec="white", mew=0.8,
                        label=P.MODE_LABEL[mode], zorder=3)
            ax.axhline(floor, ls="--", lw=0.9, color=P.MUTED, zorder=1)
            ax.set_xticks(range(3), ["Clean", "10 dB", "0 dB"])
            ax.set_xlim(-0.25, 2.25)
            ax.set_title(P.FAM_SHORT[fam], pad=2, fontweight="bold")
            P.grid(ax)
        for ax in axes:
            ax.text(1.0, floor - 0.03, "all-Stress floor", fontsize=7, color=P.MUTED, ha="center", va="top")
        axes[0].set_ylabel("Mean Macro-F1")
        axes[0].set_ylim(0, 1)
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.55, 0.97),
                   handlelength=1.6, columnspacing=1.0)
        fig.tight_layout(w_pad=0.6)
        P.save(fig, out, "fig_rq2_noise")


if __name__ == "__main__":
    main()
