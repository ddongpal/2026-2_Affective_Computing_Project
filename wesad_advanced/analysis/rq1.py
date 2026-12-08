"""E3 / RQ1: per-participant fusion gain vs. EDA/BVP error overlap (report §6.1, Fig. 3).

    python -m wesad_advanced.analysis.rq1 [--plot]
Inputs:  results/compare/{predictions,fusion_deltas,error_overlap,condition_errors}.csv
Outputs: results/rq1/{gain_vs_overlap,rq1_correlations,rq1_worsened_cases,
         rq1_disagreement_resolution,report_values}.csv
         --plot: results/rq1/fig_rq1_scatter.{pdf,png}
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..utils.report import ReportValues
from ..utils.stats import holm, paired_summary

FAMILIES = ["baseline_lr", "advanced", "abl_lr_physio"]  # abl_lr_physio = exploratory
DELTAS = [("feature_fusion", "eda"), ("feature_fusion", "bvp"),
          ("prediction_fusion", "eda"), ("prediction_fusion", "bvp")]
SHORT = {"feature_fusion": "FF", "prediction_fusion": "PF", "eda": "EDA", "bvp": "BVP"}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--plot", action="store_true", help="also save the report figure")
    args = ap.parse_args(argv)
    compare, out = args.results / "compare", args.results / "rq1"
    out.mkdir(parents=True, exist_ok=True)
    rv = ReportValues()
    fd = pd.read_csv(compare / "fusion_deltas.csv")
    ov = pd.read_csv(compare / "error_overlap.csv")
    ce = pd.read_csv(compare / "condition_errors.csv")
    pr = pd.read_csv(compare / "predictions.csv")
    ov["complementary_ratio"] = (ov["eda_only_wrong"] + ov["bvp_only_wrong"]) / ov["n_windows"]
    fd["delta"] = fd["fusion_mode"].map(SHORT) + "-" + fd["reference_mode"].map(SHORT)
    wide = fd.pivot_table(index=["model_family", "subject"], columns="delta", values="delta_macro_f1").reset_index()
    table = ov.merge(wide, on=["model_family", "subject"])
    table = table[table.model_family.isin(FAMILIES)]
    table.to_csv(out / "gain_vs_overlap.csv", index=False)

    # §5.2: error overlap pooled over the 15 participants
    for fam in ("baseline_lr", "advanced"):
        tot = table[table.model_family == fam][["n_windows", "eda_only_wrong", "bvp_only_wrong", "both_wrong"]].sum()
        rv.add("§5.2", f"{fam} windows wrong in both EDA and BVP (total)", int(tot.both_wrong))
        rv.add("§5.2", f"{fam} complementary error ratio (pooled)",
               (tot.eda_only_wrong + tot.bvp_only_wrong) / tot.n_windows)

    rows = []
    for fam in FAMILIES:
        t = table[table.model_family == fam]
        for fus, ref in DELTAS:
            name = f"{SHORT[fus]}-{SHORT[ref]}"
            r1 = spearmanr(t["complementary_ratio"], t[name])
            ok = t["error_jaccard"].notna()
            r2 = spearmanr(t.loc[ok, "error_jaccard"], t.loc[ok, name])
            rows.append({"model_family": fam, "delta": name, **paired_summary(t[name]),
                         "rho_complementary": r1.statistic, "p_complementary": r1.pvalue,
                         "rho_jaccard": r2.statistic, "p_jaccard": r2.pvalue, "n_jaccard": int(ok.sum()),
                         "worse_subjects": ";".join(t.loc[t[name] < -1e-9, "subject"])})
    corr = pd.DataFrame(rows)
    corr["p_complementary_holm"] = corr.groupby("model_family")["p_complementary"].transform(lambda s: holm(s.values))
    corr.to_csv(out / "rq1_correlations.csv", index=False)
    for r in corr.itertuples():
        rv.add("§6.1 / Fig. 3", f"{r.model_family} {r.delta} mean_delta", r.mean_delta)
        rv.add("§6.1 / Fig. 3", f"{r.model_family} {r.delta} n_worse", r.n_worse)
        rv.add("§6.1 / Fig. 3", f"{r.model_family} {r.delta} rho_complementary", r.rho_complementary)
        rv.add("§6.1 / Fig. 3", f"{r.model_family} {r.delta} p_complementary", r.p_complementary)
        rv.add("§6.1 / Fig. 3", f"{r.model_family} {r.delta} p_complementary_holm", r.p_complementary_holm)

    # Worsened participants: which condition's errors increased (fusion − reference)
    cases = []
    for fam in FAMILIES:
        c = ce[ce.model_family == fam].set_index(["subject", "input_mode", "condition_name"])["numerator"]
        d = ce[ce.model_family == fam].set_index(["subject", "input_mode", "condition_name"])["denominator"]
        t = table[table.model_family == fam]
        for fus, ref in DELTAS:
            name = f"{SHORT[fus]}-{SHORT[ref]}"
            for s in t.loc[t[name] < -1e-9, "subject"]:
                for cond in ("baseline", "amusement", "stress"):
                    cases.append({"model_family": fam, "delta": name, "subject": s, "condition": cond,
                                  "denominator": int(d[(s, ref, cond)]),
                                  "errors_reference": int(c[(s, ref, cond)]),
                                  "errors_fusion": int(c[(s, fus, cond)]),
                                  "change": int(c[(s, fus, cond)] - c[(s, ref, cond)])})
    pd.DataFrame(cases).to_csv(out / "rq1_worsened_cases.csv", index=False)

    # Auxiliary: do fusions resolve windows where exactly one single-signal model is wrong?
    res = []
    for fam in FAMILIES:
        p = pr[pr.model_family == fam].pivot_table(index="window_id", columns="input_mode", values="y_pred")
        y = pr[(pr.model_family == fam) & (pr.input_mode == "eda")].set_index("window_id")["y_true"].loc[p.index]
        we, wb = p["eda"] != y, p["bvp"] != y
        for label, mask in [("eda_only_wrong", we & ~wb), ("bvp_only_wrong", ~we & wb), ("both_wrong", we & wb)]:
            for fus in ("feature_fusion", "prediction_fusion"):
                res.append({"model_family": fam, "window_type": label, "fusion_mode": fus,
                            "n_windows": int(mask.sum()),
                            "fusion_correct": int((p.loc[mask, fus] == y[mask]).sum()),
                            "fusion_correct_rate": float((p.loc[mask, fus] == y[mask]).mean()) if mask.any() else np.nan})
    res = pd.DataFrame(res)
    res.to_csv(out / "rq1_disagreement_resolution.csv", index=False)
    for r in res[(res.model_family == "advanced") & (res.window_type == "bvp_only_wrong")].itertuples():
        rv.add("§6.1", f"advanced BVP-only-wrong windows resolved by {r.fusion_mode} (rate)", r.fusion_correct_rate)

    rv.write(out)
    print(corr[["model_family", "delta", "mean_delta", "n_improved", "n_same", "n_worse",
                "rho_complementary", "p_complementary", "rho_jaccard", "worse_subjects"]].round(3).to_string(index=False))
    if args.plot:
        plot(table, corr, out)


def plot(table: pd.DataFrame, corr: pd.DataFrame, out: Path) -> None:
    """Report Fig. 3: complementary error ratio vs fusion gain."""
    from ..utils import plotting as P
    c = corr.set_index(["model_family", "delta"])
    with P.report_style() as plt:
        fig, axes = plt.subplots(2, 2, figsize=(P.COL_W, 3.3), sharex=True, sharey=True)
        for ax, d in zip(axes.flat, ["FF-EDA", "FF-BVP", "PF-EDA", "PF-BVP"]):
            ax.axhline(0, color="#999999", lw=0.7, zorder=1)
            txt = []
            for fam in ("baseline_lr", "advanced"):
                g = table[table.model_family == fam]
                ax.scatter(g["complementary_ratio"], g[d], s=14, color=P.FAM_COLOR[fam], edgecolors="white",
                           linewidths=0.5, zorder=3, label=P.FAM_SHORT[fam])
                txt.append(f"{P.FAM_SHORT[fam][0]}: ρ = {c.loc[(fam, d), 'rho_complementary']:+.2f}".replace("-", "−"))
            ax.set_title(d.replace("-", "−"), pad=2, fontweight="bold")
            ax.text(0.97, 0.04, "\n".join(txt), transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
                    color=P.INK, linespacing=1.2)
            P.grid(ax)
        for ax in axes[:, 0]:
            ax.set_ylabel("Δ Macro-F1")
        h, lab = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, [f"{x} ({x[0]})" for x in lab], frameon=False, ncol=2, loc="lower center",
                   bbox_to_anchor=(0.5, 0.985), handletextpad=0.1)
        fig.tight_layout(h_pad=0.6, w_pad=0.4, rect=(0, 0.04, 1, 1))
        fig.supxlabel("Complementary error ratio", fontsize=8.5, y=0.0)
        P.save(fig, out, "fig_rq1_scatter")


if __name__ == "__main__":
    main()
