"""E5 / RQ3: equal (0.5) vs internally selected prediction-fusion weight (report §6.3, Table 9, Fig. 5).

w* is chosen per outer fold from inner-LOSO OOF probabilities of the configs
selected in E1 (results/<family>/inner_oof.csv); the outer test participant is
never used. Ties: closest to 0.5, then the smaller w.

    python -m wesad_advanced.analysis.rq3 [--plot]
Outputs: results/rq3/ (+ report_values.csv; --plot: fig_rq3_weights.{pdf,png})
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from wesad_starter.evaluation import summarize_predictions

from ..core.models import macro_f1, per_subject_mean_f1
from ..utils.report import ReportValues
from ..utils.stats import holm, paired_summary

FAMILIES = ["advanced", "baseline_lr", "abl_lr_physio"]
GRID = np.round(np.arange(0.0, 1.0001, 0.1), 1)


def choose_w(scores: dict[float, float]) -> float:
    best = max(scores.values())
    tied = [w for w, s in scores.items() if s >= best - 1e-12]
    return sorted(tied, key=lambda w: (abs(w - 0.5), w))[0]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--plot", action="store_true", help="also save the report figure")
    args = ap.parse_args(argv)
    results, out = args.results, args.results / "rq3"
    out.mkdir(parents=True, exist_ok=True)
    weights, preds, summaries, oracle = [], [], [], []
    for fam in FAMILIES:
        tune = pd.read_csv(results / fam / "tuning_log.csv")
        sel = tune[tune.selected & tune.input_mode.isin(["eda", "bvp"])]
        oof = pd.read_csv(results / fam / "inner_oof.csv")
        oof = oof.merge(sel[["outer_test_subject", "input_mode", "config_id"]],
                        on=["outer_test_subject", "input_mode", "config_id"])
        outer = pd.read_csv(results / fam / "predictions.csv")
        for s, g in oof.groupby("outer_test_subject", sort=False):
            w_ = g.pivot_table(index=["window_id", "inner_val_subject", "y_true"],
                               columns="input_mode", values="p_stress").reset_index()
            scores = {float(w): per_subject_mean_f1(w_["inner_val_subject"], w_["y_true"],
                                                    w * w_["eda"] + (1 - w) * w_["bvp"]) for w in GRID}
            w_star = choose_w(scores)
            weights.append({"model_family": fam, "outer_test_subject": s, "w_star": w_star,
                            "inner_score_w_star": scores[w_star], "inner_score_w_0.5": scores[0.5],
                            **{f"inner_score_w{w:.1f}": v for w, v in scores.items()}})
            o = outer[outer.subject == s]
            pe = o[o.input_mode == "eda"].set_index("window_id")
            pb = o[o.input_mode == "bvp"].set_index("window_id").loc[pe.index]
            # learned-weight fusion rows (schema of predictions.csv)
            for mode, w in (("prediction_fusion", w_star),):
                rows = pe.reset_index().copy()
                rows["p_stress"] = (w * pe["p_stress"] + (1 - w) * pb["p_stress"]).to_numpy()
                rows["y_pred"] = (rows["p_stress"] >= 0.5).astype(int)
                rows["input_mode"] = mode
                rows["model_family"] = f"{fam}_wstar"
                rows["w_eda"] = w
                preds.append(rows)
            # exploratory, NOT fair: oracle best weight on the test participant
            yt = pe["y_true"].to_numpy()
            oracle.append({"model_family": fam, "subject": s, "oracle_f1": max(
                macro_f1(yt, (w * pe["p_stress"].to_numpy() + (1 - w) * pb["p_stress"].to_numpy()) >= 0.5)
                for w in GRID)})
    W = pd.DataFrame(weights)
    W.to_csv(out / "fusion_weights.csv", index=False)
    P = pd.concat(preds, ignore_index=True)
    P.to_csv(out / "predictions_rq3.csv", index=False)

    comp = pd.read_csv(results / "compare" / "participant_metrics.csv")
    O = pd.DataFrame(oracle)
    for fam in FAMILIES:
        g = P[P.model_family == f"{fam}_wstar"]
        f1w = g.groupby("subject").apply(lambda r: macro_f1(r["y_true"], r["y_pred"]), include_groups=False)
        f105 = comp[(comp.model_family == fam) & (comp.input_mode == "prediction_fusion")].set_index("subject")["macro_f1"]
        f1w = f1w.loc[f105.index]
        ws = W[W.model_family == fam]["w_star"]
        orc = O[O.model_family == fam].set_index("subject")["oracle_f1"].loc[f105.index]
        summaries.append({"model_family": fam, "pf05_mean": f105.mean(), "pf05_sd": f105.std(ddof=1),
                          "pfw_mean": f1w.mean(), "pfw_sd": f1w.std(ddof=1), **paired_summary(f1w - f105),
                          "w_mean": ws.mean(), "w_min": ws.min(), "w_max": ws.max(),
                          "w_range": ws.max() - ws.min(), "n_w_degenerate": int(ws.isin([0.0, 1.0]).sum()),
                          "oracle_mean_EXPLORATORY_UNFAIR": orc.mean()})
        pd.DataFrame({"subject": f105.index, "pf_0.5": f105.values, "pf_wstar": f1w.values,
                      "delta": (f1w - f105).values}).to_csv(out / f"participant_rq3_{fam}.csv", index=False)
    S = pd.DataFrame(summaries)
    S["wilcoxon_p_holm"] = holm(S["wilcoxon_p"].values)
    S.to_csv(out / "rq3_summary.csv", index=False)
    print(W.pivot(index="model_family", columns="outer_test_subject", values="w_star").to_string())
    print(S.round(3).T.to_string())

    rv = ReportValues()
    for r in S[S.model_family.isin(["advanced", "baseline_lr"])].to_dict("records"):
        for k in ("w_mean", "w_min", "w_max", "w_range", "pf05_mean", "pfw_mean", "mean_delta", "n_improved",
                  "n_same", "n_worse", "ci95_low", "ci95_high", "oracle_mean_EXPLORATORY_UNFAIR"):
            rv.add("Table 9", f"{r['model_family']} {k}", r[k])
    rv.add("§6.3", "advanced folds with w* <= 0.5", int((W[W.model_family == "advanced"]["w_star"] <= 0.5).sum()))
    adv = comp[comp.model_family == "advanced"].set_index(["subject", "input_mode"])["macro_f1"]
    for s in ("S14", "S10"):
        for mode in ("bvp", "eda"):
            rv.add("§6.3", f"advanced {s} [{mode}] Macro-F1", adv.loc[(s, mode)])
    rv.write(out)
    if args.plot:
        plot(W, out)


def plot(W: pd.DataFrame, out: Path) -> None:
    """Report Fig. 5: selected EDA weight per outer fold."""
    from ..utils import plotting as P
    fams = ["baseline_lr", "abl_lr_physio", "advanced"]
    with P.report_style() as plt:
        fig, ax = plt.subplots(figsize=(P.COL_W, 1.75))
        for k, fam in enumerate(fams):
            counts = W[W.model_family == fam]["w_star"].round(1).value_counts()
            for val, n in counts.items():
                ax.scatter([val], [k], s=30 + 28 * n, color=P.FAM_COLOR[fam], edgecolors="white", linewidths=0.8,
                           zorder=3)
                ax.annotate(str(n), (val, k), ha="center", va="center", fontsize=7.5, color=P.INK, zorder=4,
                            fontweight="bold")
        ax.axvline(0.5, ls="--", lw=0.9, color=P.MUTED, zorder=1)
        ax.set_yticks(range(len(fams)), [P.FAM_SHORT[f] for f in fams])
        ax.set_ylim(-0.6, 2.6)
        ax.set_xlim(-0.05, 1.05)
        ax.set_xticks(np.round(np.arange(0, 1.01, 0.2), 1))
        ax.set_xlabel("Selected EDA weight $w^*_{\\mathrm{EDA}}$\n(← favours BVP | favours EDA →)")
        P.grid(ax, "x")
        P.save(fig, out, "fig_rq3_weights")


if __name__ == "__main__":
    main()
