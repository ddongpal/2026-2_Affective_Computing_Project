"""E6 / RQ4: is the fusion gain just an ensemble effect? (report §6.4, Table 10, Fig. 6)

Per outer fold and repetition, two participant-level bootstrap samples (14
draws with replacement from the 14 outer-training participants) train
E^1, E^2 (EDA) and B^1, B^2 (BVP) with the fold's E1-selected config (no
re-tuning). All conditions use 2 members and the same 513 test windows.

    python -m wesad_advanced.analysis.rq4 [--n-jobs 96] [--plot]
Outputs: results/rq4/ (+ report_values.csv; --plot: fig_rq4_ensembles.{pdf,png})
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..core.models import FAMILIES, _fit, macro_f1, outer_subjects, positive_proba
from ..utils.report import ReportValues
from ..utils.stats import bootstrap_ci, holm, paired_summary

RUN_FAMILIES = ["advanced", "baseline_lr", "abl_lr_physio"]
R = 5
CONDITIONS = {
    "E1": ("E1",), "B1": ("B1",),
    "EDAx2": ("E1", "E2"), "BVPx2": ("B1", "B2"),
    "EDA+BVP_main": ("E1", "B2"), "EDA+BVP_sens": ("E1", "B1"),
}


def member_job(fam_name: str, f: pd.DataFrame, tune: pd.DataFrame, s: str, fold_index: int, rep: int) -> pd.DataFrame:
    fam = FAMILIES[fam_name]
    seed = 3000 + 10 * fold_index + rep
    rng = np.random.default_rng(seed)
    train_subjects = outer_subjects(f[f.subject != s])
    test = f[f.subject == s]
    out = []
    for b in (1, 2):
        draw = rng.choice(train_subjects, size=len(train_subjects), replace=True)
        train = pd.concat([f[f.subject == d] for d in draw], ignore_index=True)
        assert set(train.y_true) == {0, 1}
        for mode, tag in (("eda", "E"), ("bvp", "B")):
            cid = int(tune[(tune.outer_test_subject == s) & (tune.input_mode == mode) & tune.selected].config_id.iloc[0])
            pipe, _ = _fit(fam.factory(**fam.grid[cid]), train[fam.columns(mode)], train["y_true"])
            out.append(pd.DataFrame({
                "model_family": fam_name, "outer_test_subject": s, "rep": rep, "seed": seed,
                "member": f"{tag}{b}", "input_mode": mode, "config_id": cid,
                "bootstrap_subjects": ";".join(draw), "n_unique_subjects": len(set(draw)),
                "n_train_windows": len(train), "window_id": test["window_id"].to_numpy(),
                "original_condition": test["original_condition"].to_numpy(),
                "y_true": test["y_true"].to_numpy(),
                "p_stress": positive_proba(pipe, test[fam.columns(mode)])}))
    return pd.concat(out, ignore_index=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--n-jobs", type=int, default=96)
    ap.add_argument("--plot", action="store_true", help="also save the report figure")
    args = ap.parse_args(argv)
    results, out, n_jobs = args.results, args.results / "rq4", args.n_jobs
    out.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(results / "advanced" / "features_adv.csv")
    subjects = outer_subjects(f)
    tunes = {fam: pd.read_csv(results / fam / "tuning_log.csv") for fam in RUN_FAMILIES}
    parts = Parallel(n_jobs=n_jobs)(
        delayed(member_job)(fam, f, tunes[fam], s, i, r)
        for fam in RUN_FAMILIES for i, s in enumerate(subjects) for r in range(R))
    M = pd.concat(parts, ignore_index=True)
    M.to_csv(out / "member_predictions.csv", index=False)

    P = M.pivot_table(index=["model_family", "outer_test_subject", "rep", "window_id", "y_true"],
                      columns="member", values="p_stress").reset_index()
    metric_rows, div_rows = [], []
    for (fam, s, rep), g in P.groupby(["model_family", "outer_test_subject", "rep"]):
        y = g["y_true"].to_numpy()
        for cond, members in CONDITIONS.items():
            p = g[list(members)].mean(axis=1).to_numpy()
            metric_rows.append({"model_family": fam, "subject": s, "rep": rep, "condition": cond,
                                "macro_f1": macro_f1(y, (p >= 0.5).astype(int))})
        for a, b in (("E1", "E2"), ("B1", "B2"), ("E1", "B2"), ("E1", "B1")):
            pa, pb = g[a].to_numpy(), g[b].to_numpy()
            ya, yb = pa >= 0.5, pb >= 0.5
            wa, wb = ya != y, yb != y
            union = (wa | wb).sum()
            corr = np.corrcoef(pa, pb)[0, 1] if pa.std() > 0 and pb.std() > 0 else np.nan
            div_rows.append({"model_family": fam, "subject": s, "rep": rep, "pair": f"{a}-{b}",
                             "disagreement": float((ya != yb).mean()), "prob_corr": corr,
                             "error_jaccard": float((wa & wb).sum() / union) if union else np.nan})
    met = pd.DataFrame(metric_rows)
    met.to_csv(out / "ensemble_metrics_by_rep.csv", index=False)
    # average repetitions inside each participant, then summarize over 15 participants
    per = met.groupby(["model_family", "condition", "subject"])["macro_f1"].mean().reset_index()
    per.to_csv(out / "ensemble_metrics.csv", index=False)
    wide = per.pivot_table(index="subject", columns=["model_family", "condition"], values="macro_f1")
    summ, deltas = [], []
    for fam in RUN_FAMILIES:
        for cond in CONDITIONS:
            x = wide[(fam, cond)]
            summ.append({"model_family": fam, "condition": cond, "mean": x.mean(), "sd": x.std(ddof=1),
                         "delta_vs_main": (x - wide[(fam, "EDA+BVP_main")]).mean()})
        for a, b in (("EDA+BVP_main", "EDAx2"), ("EDA+BVP_main", "BVPx2"), ("EDAx2", "E1"),
                     ("BVPx2", "B1"), ("EDA+BVP_sens", "EDAx2"), ("EDA+BVP_sens", "BVPx2")):
            deltas.append({"model_family": fam, "contrast": f"{a} - {b}",
                           **paired_summary(wide[(fam, a)] - wide[(fam, b)])})
    pd.DataFrame(summ).to_csv(out / "rq4_summary.csv", index=False)
    D = pd.DataFrame(deltas)
    D["wilcoxon_p_holm"] = D.groupby("model_family")["wilcoxon_p"].transform(lambda s: holm(s.values))
    D.to_csv(out / "rq4_contrasts.csv", index=False)
    div = pd.DataFrame(div_rows).groupby(["model_family", "pair", "subject"])[
        ["disagreement", "prob_corr", "error_jaccard"]].mean().groupby(["model_family", "pair"]).mean().reset_index()
    div.to_csv(out / "diversity.csv", index=False)
    print(pd.DataFrame(summ).round(3).to_string(index=False))
    print(D[["model_family", "contrast", "mean_delta", "n_improved", "n_same", "n_worse", "wilcoxon_p"]].round(3).to_string(index=False))
    print(div.round(3).to_string(index=False))

    rv = ReportValues()
    S = pd.DataFrame(summ).set_index(["model_family", "condition"])
    for fam in ("advanced", "baseline_lr"):
        for cond in CONDITIONS:
            rv.add("Table 10", f"{fam} {cond} mean Macro-F1", S.loc[(fam, cond), "mean"])
        for pair in ("E1-E2", "B1-B2", "E1-B2"):
            rv.add("Table 10", f"{fam} {pair} prob_corr", div.set_index(["model_family", "pair"]).loc[(fam, pair), "prob_corr"])
        for r in D[D.model_family == fam].itertuples():
            for k in ("mean_delta", "n_improved", "n_same", "n_worse"):
                rv.add("§6.4", f"{fam} {r.contrast} {k}", getattr(r, k))
    rv.write(out)
    if args.plot:
        plot(per, out)


def plot(per: pd.DataFrame, out: Path) -> None:
    """Report Fig. 6: single members, same-signal ensembles and EDA+BVP."""
    from ..utils import plotting as P
    conds = ["E1", "EDAx2", "B1", "BVPx2", "EDA+BVP_main"]
    clab = ["E¹", "EDA×2", "B¹", "BVP×2", "EDA\n+BVP"]
    off = {"baseline_lr": -0.22, "abl_lr_physio": 0.0, "advanced": 0.22}
    with P.report_style() as plt:
        fig, ax = plt.subplots(figsize=(P.COL_W, 2.4))
        ax.axvspan(3.5, 4.5, color="#f3f3f3", zorder=0)
        for fam in ("baseline_lr", "abl_lr_physio", "advanced"):
            for i, c in enumerate(conds):
                v = per[(per.model_family == fam) & (per.condition == c)]["macro_f1"].to_numpy()
                lo, hi = bootstrap_ci(v)
                ax.vlines(i + off[fam], lo, hi, color=P.FAM_COLOR[fam], lw=1.2, zorder=2)
                ax.scatter([i + off[fam]], [v.mean()], s=26, color=P.FAM_COLOR[fam], edgecolors=P.INK,
                           linewidths=0.6, zorder=3, label=P.FAM_SHORT[fam] if i == 0 else None)
        ax.set_xticks(range(len(conds)), clab)
        ax.set_xlim(-0.5, len(conds) - 0.5)
        ax.set_ylabel("Mean Macro-F1 (95% CI)")
        P.grid(ax)
        ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.1,
                  columnspacing=1.0)
        P.save(fig, out, "fig_rq4_ensembles")


if __name__ == "__main__":
    main()
