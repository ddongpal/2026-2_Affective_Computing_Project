"""X3 (exploratory, not used for RQ verdicts): does feature fusion follow one signal?

Dominance index per participant: DI = (D_BVP - D_EDA) / (D_BVP + D_EDA),
D_x = mean |p_FF - p_x|. +1: FF follows EDA, -1: FF follows BVP.
Post-hoc description only; never used to select models or participants.

    python -m wesad_advanced.supplementary.x3_dominance [--plot]
Outputs: results/x3_dominance/ (+ report_values.csv; --plot: fig_dominance.png)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..utils.report import ReportValues
from ..utils.stats import holm, paired_summary

FAMILIES = ["baseline_lr", "abl_lr_physio", "abl_gbm_base", "advanced"]


def dominance(p_ff, p_eda, p_bvp) -> float:
    d_e, d_b = np.mean(np.abs(p_ff - p_eda)), np.mean(np.abs(p_ff - p_bvp))
    return float((d_b - d_e) / (d_b + d_e)) if d_b + d_e > 0 else 0.0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--plot", action="store_true", help="also save the dominance figure")
    args = ap.parse_args(argv)
    results, out = args.results, args.results / "x3_dominance"
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(results / "compare" / "predictions.csv")
    pm = pd.read_csv(results / "compare" / "participant_metrics.csv").pivot_table(
        index=["model_family", "subject"], columns="input_mode", values="macro_f1")
    rows = []
    for (fam, s), g in pred.groupby(["model_family", "subject"]):
        w = g.pivot(index="window_id", columns="input_mode", values="p_stress")
        y = g.pivot(index="window_id", columns="input_mode", values="y_pred")
        f = pm.loc[(fam, s)]
        di = dominance(w["feature_fusion"], w["eda"], w["bvp"])
        weaker = "eda" if f["eda"] < f["bvp"] else ("bvp" if f["bvp"] < f["eda"] else "tie")
        followed = "eda" if di > 0 else "bvp"
        rows.append({"model_family": fam, "subject": s, "DI": di, "abs_DI": abs(di),
                     "agree_ff_eda": float((y["feature_fusion"] == y["eda"]).mean()),
                     "agree_ff_bvp": float((y["feature_fusion"] == y["bvp"]).mean()),
                     "f1_eda": f["eda"], "f1_bvp": f["bvp"], "f1_ff": f["feature_fusion"],
                     "ff_minus_eda": f["feature_fusion"] - f["eda"], "ff_minus_bvp": f["feature_fusion"] - f["bvp"],
                     "ff_minus_best": f["feature_fusion"] - max(f["eda"], f["bvp"]),
                     "followed": followed, "weaker_signal": weaker,
                     "followed_weaker": weaker != "tie" and followed == weaker})
    D = pd.DataFrame(rows)
    D.to_csv(out / "dominance_index.csv", index=False)

    summ = []
    for fam, g in D.groupby("model_family"):
        rho_e = spearmanr(g["abs_DI"], g["ff_minus_eda"])
        rho_b = spearmanr(g["abs_DI"], g["ff_minus_bvp"])
        fw = g[g.followed_weaker]
        summ.append({"model_family": fam, "abs_DI_median": g["abs_DI"].median(), "abs_DI_mean": g["abs_DI"].mean(),
                     "n_abs_DI_gt_0.5": int((g["abs_DI"] > 0.5).sum()),
                     "n_follow_eda": int((g["followed"] == "eda").sum()),
                     "agree_ff_eda_mean": g["agree_ff_eda"].mean(), "agree_ff_bvp_mean": g["agree_ff_bvp"].mean(),
                     "n_followed_weaker": len(fw),
                     # fusion is reported against EDA and against BVP only; "best single" (per-participant
                     # max) is kept as a post-hoc diagnostic, never as a comparison baseline
                     "ff_minus_eda_followed_weaker": fw["ff_minus_eda"].mean(),
                     "ff_minus_bvp_followed_weaker": fw["ff_minus_bvp"].mean(),
                     "ff_minus_eda_followed_stronger": g[~g.followed_weaker]["ff_minus_eda"].mean(),
                     "ff_minus_bvp_followed_stronger": g[~g.followed_weaker]["ff_minus_bvp"].mean(),
                     "ff_minus_best_followed_weaker": fw["ff_minus_best"].mean(),
                     "ff_minus_best_followed_stronger": g[~g.followed_weaker]["ff_minus_best"].mean(),
                     "rho_absDI_ffminuseda": rho_e.statistic, "p_absDI_ffminuseda": rho_e.pvalue,
                     "rho_absDI_ffminusbvp": rho_b.statistic, "p_absDI_ffminusbvp": rho_b.pvalue})
    S = pd.DataFrame(summ).set_index("model_family").loc[FAMILIES].reset_index()
    S.to_csv(out / "dominance_summary.csv", index=False)

    wide = D.pivot(index="subject", columns="model_family", values="abs_DI")
    C = pd.DataFrame([{"contrast": f"|DI| advanced - {ref}", **paired_summary(wide["advanced"] - wide[ref])}
                      for ref in ("baseline_lr", "abl_lr_physio", "abl_gbm_base")])
    C["wilcoxon_p_holm"] = holm(C["wilcoxon_p"].values)
    C.to_csv(out / "dominance_contrast.csv", index=False)
    print(S.round(3).T.to_string())
    print(C[["contrast", "mean_delta", "n_improved", "n_worse", "wilcoxon_p", "wilcoxon_p_holm"]].round(3).to_string(index=False))

    rv = ReportValues()
    for r in C.itertuples():
        rv.add("§7 X3", f"{r.contrast} wilcoxon_p", r.wilcoxon_p)
    for r in S[S.model_family.isin(["advanced", "baseline_lr"])].to_dict("records"):
        for k in ("n_followed_weaker", "ff_minus_eda_followed_weaker", "ff_minus_bvp_followed_weaker"):
            rv.add("§7 X3", f"{r['model_family']} {k}", r[k])
    rv.write(out)
    if args.plot:
        plot(D, out)


def plot(D: pd.DataFrame, out: Path) -> None:
    """FF − EDA vs FF − BVP per participant, coloured by the followed signal (not a report figure)."""
    from ..utils.plotting import pyplot, save
    plt = pyplot()
    # x = FF - EDA, y = FF - BVP (fusion is only compared with each single signal, never with a
    # per-participant best); colour = whether FF followed that participant's weaker signal (post-hoc)
    lim = 1.08 * float(np.nanmax(np.abs(D[["ff_minus_eda", "ff_minus_bvp"]].to_numpy())))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharey=True, sharex=True)
    for ax, fam in zip(axes, FAMILIES):
        g = D[D.model_family == fam]
        ax.axhspan(-lim, 0, xmin=0, xmax=0.5, color="#f2f2f2", zorder=0)
        for weak, c, lab in ((False, "#257de0", "followed stronger signal"), (True, "#ec4647", "followed weaker signal")):
            h = g[g.followed_weaker == weak]
            ax.scatter(h["ff_minus_eda"], h["ff_minus_bvp"], s=28, c=c, edgecolors="white", linewidths=0.8,
                       label=lab, zorder=3)
        for r in g.itertuples():
            ax.annotate(r.subject, (r.ff_minus_eda, r.ff_minus_bvp), fontsize=6.5, color="#444444",
                        xytext=(3, 2), textcoords="offset points")
        ax.axhline(0, c="#999999", lw=0.7)
        ax.axvline(0, c="#999999", lw=0.7)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_title(fam, fontsize=10)
        ax.set_xlabel("FF − EDA (Macro-F1)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("FF − BVP (Macro-F1)")
    axes[0].text(-lim * 0.95, -lim * 0.93, "worse than both", fontsize=7, color="#666666")
    axes[-1].legend(fontsize=7, loc="upper left", frameon=False)
    fig.tight_layout()
    save(fig, out, "fig_dominance", report=False)


if __name__ == "__main__":
    main()
