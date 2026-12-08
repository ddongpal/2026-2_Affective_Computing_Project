"""X2 (exploratory, not used for RQ verdicts): Platt calibration before prediction fusion.

Per outer fold and input mode, a 1-D logistic map p' = sigmoid(a*logit(p)+b)
is fitted on the inner-LOSO OOF probabilities of the E1-selected config
(outer-training participants only) and applied to the outer test
participant. Calibrated PF = mean of calibrated EDA and BVP probabilities.
RQ3's weight is re-selected on calibrated OOF probabilities with the E5 rule.
No model is retrained; the outer test participant is never used for fitting.

    python -m wesad_advanced.supplementary.x2_calibration [--plot]
Outputs: results/x2_calibration/ (+ report_values.csv; --plot: fig_reliability.png)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..analysis.rq3 import GRID, choose_w
from ..core.models import macro_f1, per_subject_mean_f1
from ..utils.report import ReportValues
from ..utils.stats import holm, paired_summary

FAMILIES = ["advanced", "abl_gbm_base", "abl_lr_physio", "baseline_lr"]
TRAINED = ["eda", "bvp", "feature_fusion"]
MODES = [*TRAINED, "prediction_fusion"]
EPS = 1e-6
CASES = [("S14", 2), ("S10", 1)]  # (subject, original condition) discussed in the report


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_platt(p, y) -> tuple[float, float]:
    m = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p).reshape(-1, 1), np.asarray(y))
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def apply_platt(p, a: float, b: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(a * _logit(p) + b)))


def ece(p, y, bins: int = 10) -> float:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == k].mean() - y[idx == k].mean()) * (idx == k).mean()
                     for k in range(bins) if (idx == k).any()))


def selected_oof(results: Path, fam: str) -> pd.DataFrame:
    tune = pd.read_csv(results / fam / "tuning_log.csv")
    sel = tune[tune.selected][["outer_test_subject", "input_mode", "config_id"]]
    return pd.read_csv(results / fam / "inner_oof.csv").merge(sel, on=["outer_test_subject", "input_mode", "config_id"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--plot", action="store_true", help="also save the reliability figure")
    args = ap.parse_args(argv)
    results, out = args.results, args.results / "x2_calibration"
    out.mkdir(parents=True, exist_ok=True)
    params, preds, w_rows = [], [], []
    for fam in FAMILIES:
        oof = selected_oof(results, fam)
        outer = pd.read_csv(results / fam / "predictions.csv")
        for s, g in oof.groupby("outer_test_subject", sort=False):
            assert s not in set(g["inner_val_subject"]), "outer test participant inside inner OOF"
            o = outer[outer.subject == s]
            cal = {}
            oof_cal = {}
            for mode in TRAINED:
                gm = g[g.input_mode == mode].sort_values("window_id")
                a, b = fit_platt(gm["p_stress"], gm["y_true"])
                params.append({"model_family": fam, "outer_test_subject": s, "input_mode": mode,
                               "a": a, "b": b, "n_oof": len(gm)})
                om = o[o.input_mode == mode].set_index("window_id")
                cal[mode] = (om, apply_platt(om["p_stress"], a, b))
                oof_cal[mode] = gm.set_index("window_id").assign(p_cal=apply_platt(gm["p_stress"], a, b))
            base = cal["eda"][0]
            p_raw = {m: cal[m][0]["p_stress"].loc[base.index].to_numpy() for m in TRAINED}
            p_cal = {m: pd.Series(cal[m][1], index=cal[m][0].index).loc[base.index].to_numpy() for m in TRAINED}
            p_raw["prediction_fusion"] = (p_raw["eda"] + p_raw["bvp"]) / 2
            p_cal["prediction_fusion"] = (p_cal["eda"] + p_cal["bvp"]) / 2

            # RQ3 on calibrated OOF probabilities (same rule as E5)
            e, bv = oof_cal["eda"], oof_cal["bvp"].loc[oof_cal["eda"].index]
            scores = {float(w): per_subject_mean_f1(e["inner_val_subject"], e["y_true"],
                                                    w * e["p_cal"] + (1 - w) * bv["p_cal"]) for w in GRID}
            w_star = choose_w(scores)
            p_cal["prediction_fusion_wstar"] = w_star * p_cal["eda"] + (1 - w_star) * p_cal["bvp"]
            w_rows.append({"model_family": fam, "outer_test_subject": s, "w_star_calibrated": w_star})

            for kind, pp in (("raw", p_raw), ("calibrated", p_cal)):
                for mode, p in pp.items():
                    preds.append(pd.DataFrame({
                        "model_family": fam, "calibration": kind, "input_mode": mode, "subject": s,
                        "window_id": base.index, "original_condition": base["original_condition"].to_numpy(),
                        "y_true": base["y_true"].to_numpy(), "p_stress": p, "y_pred": (p >= 0.5).astype(int)}))
    pd.DataFrame(params).to_csv(out / "calibration_params.csv", index=False)
    P = pd.concat(preds, ignore_index=True)
    # sanity: raw rows reproduce E2 decisions
    e2 = pd.read_csv(results / "compare" / "predictions.csv").set_index(["model_family", "input_mode", "window_id"])
    r = P[P.calibration == "raw"].set_index(["model_family", "input_mode", "window_id"])
    assert (r["y_pred"].values == e2.loc[r.index, "y_pred"].values).all(), "raw != E2"
    P.to_csv(out / "calibrated_predictions.csv", index=False)

    # pooled calibration metrics (513 windows)
    rows = []
    for (fam, kind, mode), g in P.groupby(["model_family", "calibration", "input_mode"]):
        p, y = g["p_stress"].to_numpy(), g["y_true"].to_numpy()
        rows.append({"model_family": fam, "calibration": kind, "input_mode": mode,
                     "brier": float(np.mean((p - y) ** 2)), "ece10": ece(p, y),
                     "frac_below_0.05": float((p < 0.05).mean()), "frac_above_0.95": float((p > 0.95).mean())})
    pd.DataFrame(rows).to_csv(out / "calibration_metrics.csv", index=False)

    f1 = P.groupby(["model_family", "calibration", "input_mode", "subject"]).apply(
        lambda g: macro_f1(g["y_true"], g["y_pred"]), include_groups=False).rename("macro_f1").reset_index()
    f1.to_csv(out / "calibrated_f1.csv", index=False)
    wide = f1.pivot_table(index="subject", columns=["model_family", "calibration", "input_mode"], values="macro_f1")
    rows = []
    for fam in FAMILIES:
        for mode in MODES:
            rows.append({"model_family": fam, "contrast": f"{mode}: calibrated - raw",
                         **paired_summary(wide[(fam, "calibrated", mode)] - wide[(fam, "raw", mode)])})
        for ref in ("eda", "bvp"):
            for kind in ("raw", "calibrated"):
                rows.append({"model_family": fam, "contrast": f"{kind}: PF - {ref}",
                             **paired_summary(wide[(fam, kind, "prediction_fusion")] - wide[(fam, kind, ref)])})
        rows.append({"model_family": fam, "contrast": "calibrated: PF w* - PF 0.5",
                     **paired_summary(wide[(fam, "calibrated", "prediction_fusion_wstar")]
                                      - wide[(fam, "calibrated", "prediction_fusion")])})
    C = pd.DataFrame(rows)
    C["wilcoxon_p_holm"] = C.groupby("model_family")["wilcoxon_p"].transform(lambda s: holm(s.values))
    C.to_csv(out / "calibrated_contrasts.csv", index=False)

    W = pd.DataFrame(w_rows)
    rq3_raw = pd.read_csv(results / "rq3" / "fusion_weights.csv")[["model_family", "outer_test_subject", "w_star"]]
    W = W.merge(rq3_raw, on=["model_family", "outer_test_subject"], how="left")
    W.to_csv(out / "rq3_calibrated.csv", index=False)

    case_rows = []
    for s, cond in CASES:
        g = P[(P.subject == s) & (P.original_condition == cond) & P.input_mode.isin(MODES)]
        m = g.groupby(["model_family", "calibration", "input_mode"])["p_stress"].mean().unstack("input_mode")
        case_rows.append(m.assign(subject=s, original_condition=cond).reset_index())
    pd.concat(case_rows).to_csv(out / "case_probs.csv", index=False)

    rv = ReportValues()
    cm = pd.read_csv(out / "calibration_metrics.csv").set_index(["model_family", "calibration", "input_mode"])
    for kind in ("raw", "calibrated"):
        rv.add("§7 X2", f"advanced {kind} [feature_fusion] fraction p > 0.95",
               cm.loc[("advanced", kind, "feature_fusion"), "frac_above_0.95"])
        rv.add("§7 X2", f"advanced {kind} [feature_fusion] ECE (10 bins)", cm.loc[("advanced", kind, "feature_fusion"), "ece10"])
        rv.add("§7 X2", f"advanced {kind} [prediction_fusion] mean Macro-F1",
               wide[("advanced", kind, "prediction_fusion")].mean())
    cp = pd.concat(case_rows).set_index(["model_family", "calibration", "subject"])
    rv.add("§7 X2", "advanced calibrated S14 Stress windows: mean EDA prob", cp.loc[("advanced", "calibrated", "S14"), "eda"])
    rv.write(out)

    print(pd.read_csv(out / "calibration_metrics.csv").round(3).to_string(index=False))
    print(C[["model_family", "contrast", "mean_delta", "n_improved", "n_same", "n_worse", "wilcoxon_p"]].round(3).to_string(index=False))
    print(W.groupby("model_family")[["w_star_calibrated", "w_star"]].agg(["mean", "min", "max"]).round(2).to_string())
    print(pd.read_csv(out / "case_probs.csv").round(3).to_string(index=False))
    if args.plot:
        plot(P, out)


def plot(P: pd.DataFrame, out: Path) -> None:
    """Reliability curves of Advanced before/after Platt calibration (not a report figure)."""
    from ..utils.plotting import pyplot, save
    plt = pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
    for ax, mode in zip(axes, TRAINED):
        for kind, c in (("raw", "#E45756"), ("calibrated", "#4C78A8")):
            g = P[(P.model_family == "advanced") & (P.calibration == kind) & (P.input_mode == mode)]
            idx = np.minimum((g["p_stress"] * 10).astype(int), 9)
            t = g.groupby(idx).agg(p=("p_stress", "mean"), y=("y_true", "mean"))
            ax.plot(t["p"], t["y"], "o-", c=c, label=kind, ms=3)
        ax.plot([0, 1], [0, 1], "k--", lw=0.7)
        ax.set_title(f"Advanced {mode}")
        ax.set_xlabel("mean predicted p(Stress)")
    axes[0].set_ylabel("observed Stress rate")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save(fig, out, "fig_reliability", report=False)


if __name__ == "__main__":
    main()
