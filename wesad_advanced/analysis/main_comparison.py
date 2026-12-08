"""E2: common four-condition comparison (report §5, Tables 4-7, Fig. 2).

    python -m wesad_advanced.analysis.main_comparison [--plot]
Inputs:  results/compare/*.csv, results/advanced/{tuning_log,window_manifest_adv}.csv
Outputs: results/stats/{table1_summary,e2_model_effect,e2_ablation_2x2,e2_fusion_effect,
         e2_condition_errors_total,report_values}.csv
         --plot: results/stats/fig_main_comparison.{pdf,png}
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils.report import ReportValues
from ..utils.stats import FAMILY_ORDER, MODE_ORDER, add_holm, bootstrap_ci, paired_summary

ABLATION = [("feature_effect_with_LR", "abl_lr_physio", "baseline_lr"),
            ("feature_effect_with_GBM", "advanced", "abl_gbm_base"),
            ("classifier_effect_with_base", "abl_gbm_base", "baseline_lr"),
            ("classifier_effect_with_physio", "advanced", "abl_lr_physio")]


def fmt(m: float, s: float) -> str:
    return f"{m:.3f} ± {s:.3f}"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--plot", action="store_true", help="also save the report figure")
    args = ap.parse_args(argv)
    compare, out = args.results / "compare", args.results / "stats"
    out.mkdir(parents=True, exist_ok=True)
    rv = ReportValues()
    pm = pd.read_csv(compare / "participant_metrics.csv")
    wide = pm.pivot_table(index="subject", columns=["model_family", "input_mode"], values="macro_f1")

    # Table 4: mean ± SD
    s = pm.groupby(["model_family", "input_mode"])["macro_f1"].agg(["mean", "std"]).reset_index()
    t1 = s.assign(cell=[fmt(m, sd) for m, sd in zip(s["mean"], s["std"])]).pivot(
        index="model_family", columns="input_mode", values="cell").reindex(FAMILY_ORDER)[MODE_ORDER]
    t1.to_csv(out / "table1_summary.csv")
    for r in s.itertuples():
        rv.add("Table 4", f"{r.model_family} [{r.input_mode}] mean", r.mean)
        rv.add("Table 4", f"{r.model_family} [{r.input_mode}] sd", r.std)

    # Table 5 (top): model-improvement effect, family − baseline within the same mode
    rows = []
    for fam in FAMILY_ORDER[1:]:
        for mode in MODE_ORDER:
            d = wide[(fam, mode)] - wide[("baseline_lr", mode)]
            rows.append({"model_family": fam, "reference": "baseline_lr", "input_mode": mode, **paired_summary(d)})
    me = add_holm(pd.DataFrame(rows), ["model_family"])
    me.to_csv(out / "e2_model_effect.csv", index=False)
    for r in me[me.model_family == "advanced"].itertuples():
        for k in ("mean_delta", "n_improved", "n_same", "n_worse", "ci95_low", "wilcoxon_p_holm"):
            rv.add("Table 5", f"advanced - baseline_lr [{r.input_mode}] {k}", getattr(r, k))

    # Table 5 (bottom): 2x2 ablation decomposition (feature effect / classifier effect)
    rows = []
    for label, fa, fb in ABLATION:
        for mode in MODE_ORDER:
            rows.append({"contrast": label, "a": fa, "b": fb, "input_mode": mode,
                         **paired_summary(wide[(fa, mode)] - wide[(fb, mode)])})
    ab = add_holm(pd.DataFrame(rows), ["contrast"])
    ab.to_csv(out / "e2_ablation_2x2.csv", index=False)
    for r in ab.itertuples():
        rv.add("Table 5", f"{r.contrast} [{r.input_mode}] mean_delta", r.mean_delta)
    feat = ab[ab.contrast.str.startswith("feature_effect")]["mean_delta"]
    rv.add("§5.1", "feature effect min over 8 cells", feat.min())
    rv.add("§5.1", "feature effect max over 8 cells", feat.max())

    # Fusion effect: fusion − single within the same family (Table 7 bottom rows, §5.2)
    fd = pd.read_csv(compare / "fusion_deltas.csv")
    rows = []
    for (fam, fus, ref), g in fd.groupby(["model_family", "fusion_mode", "reference_mode"], sort=False):
        rows.append({"model_family": fam, "fusion_mode": fus, "reference_mode": ref,
                     **paired_summary(g.sort_values("subject")["delta_macro_f1"])})
    fe = add_holm(pd.DataFrame(rows), ["model_family"])
    fe.to_csv(out / "e2_fusion_effect.csv", index=False)
    for r in fe[fe.model_family.isin(["baseline_lr", "advanced"])].itertuples():
        for k in ("mean_delta", "sd_delta", "n_improved", "n_same", "n_worse", "wilcoxon_p_holm"):
            rv.add("Table 7", f"{r.model_family} {r.fusion_mode} - {r.reference_mode} {k}", getattr(r, k))

    # Table 6: condition errors (totals + participant median/range of error rate)
    ce = pd.read_csv(compare / "condition_errors.csv")
    agg = ce.groupby(["model_family", "input_mode", "condition_name", "error_type"]).agg(
        numerator=("numerator", "sum"), denominator=("denominator", "sum"),
        rate_median=("error_rate", "median"), rate_min=("error_rate", "min"),
        rate_max=("error_rate", "max")).reset_index()
    agg["rate_total"] = agg["numerator"] / agg["denominator"]
    agg.to_csv(out / "e2_condition_errors_total.csv", index=False)
    for r in agg[agg.model_family.isin(["baseline_lr", "advanced"])].itertuples():
        rv.add("Table 6", f"{r.model_family} [{r.input_mode}] {r.condition_name} {r.error_type} count", r.numerator)
        rv.add("Table 6", f"{r.model_family} [{r.input_mode}] {r.condition_name} {r.error_type} rate", r.rate_total)

    # §3.1: windows kept / excluded (segmentation of the provided starter code)
    man = pd.read_csv(args.results / "advanced" / "window_manifest_adv.csv")
    rv.add("§3.1", "candidate windows", len(man))
    rv.add("§3.1", "kept windows", int(man["included"].sum()))
    for reason, n in man.loc[~man["included"], "exclusion_reason"].value_counts().items():
        rv.add("§3.1", f"excluded: {reason}", int(n))
    kept = man[man["included"]]
    for cond, n in kept["original_condition"].map({1: "Baseline", 2: "Stress", 3: "Amusement"}).value_counts().items():
        rv.add("§3.1", f"kept windows {cond}", int(n))
    per = kept.groupby("subject").size()
    rv.add("§3.1", "windows per participant min", int(per.min()))
    rv.add("§3.1", "windows per participant max", int(per.max()))

    # Appendix Table A.1: most frequently selected Advanced configuration per mode
    tl = pd.read_csv(args.results / "advanced" / "tuning_log.csv")
    sel = tl[tl.selected]
    for mode, g in sel.groupby("input_mode"):
        cfg = g[["max_depth", "learning_rate", "max_iter"]].astype(str).agg(" / ".join, axis=1).value_counts()
        rv.add("Table A.1", f"advanced [{mode}] most frequent config (max_depth / learning_rate / max_iter)", cfg.index[0])
        rv.add("Table A.1", f"advanced [{mode}] folds with that config", int(cfg.iloc[0]))

    rv.write(out)
    print(t1.to_string())
    if args.plot:
        plot(pm, out)


def plot(pm: pd.DataFrame, out: Path) -> None:
    """Report Fig. 2: participant Macro-F1 for the four conditions."""
    from ..utils import plotting as P
    with P.report_style() as plt:
        fig, ax = plt.subplots(figsize=(P.FULL_W, 2.6))
        width = 0.2
        for i, mode in enumerate(P.MODES):
            for j, fam in enumerate(P.FAMS):
                x0 = i + (j - 1.5) * width
                v = pm[(pm.model_family == fam) & (pm.input_mode == mode)]["macro_f1"].to_numpy()
                jitter = np.random.default_rng(i * 10 + j).uniform(-0.055, 0.055, v.size)
                ax.scatter(x0 + jitter, v, s=8, color=P.FAM_COLOR[fam], alpha=0.4, linewidths=0, zorder=2)
                lo, hi = bootstrap_ci(v)
                ax.vlines(x0, lo, hi, color=P.INK, lw=1.3, zorder=3)
                ax.scatter([x0], [v.mean()], s=42, color=P.FAM_COLOR[fam], edgecolors=P.INK, linewidths=0.7,
                           zorder=4, label=P.FAM_LABEL[fam] if i == 0 else None)
        ax.set_xticks(range(4), ["EDA", "BVP", "Feature fusion (FF)", "Prediction fusion (PF)"], fontsize=9)
        ax.set_ylabel("Participant Macro-F1")
        ax.set_ylim(0.15, 1.03)
        ax.set_xlim(-0.5, 3.5)
        P.grid(ax)
        ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.2,
                  columnspacing=1.2)
        P.save(fig, out, "fig_main_comparison")


if __name__ == "__main__":
    main()
