"""X5 (exploratory, not used for RQ verdicts): RQ4 training-budget table (no new training).

Puts the bootstrap members (RQ4) next to the full 14-participant models (E2)
to show how much weaker a single member is.

    python -m wesad_advanced.supplementary.x5_rq4_budget
Outputs: results/x5_rq4_budget/{budget_table,report_values}.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..utils.report import ReportValues

FAMILIES = ["advanced", "baseline_lr", "abl_lr_physio"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    results, out = args.results, args.results / "x5_rq4_budget"
    out.mkdir(parents=True, exist_ok=True)
    mem = pd.read_csv(results / "rq4" / "member_predictions.csv",
                      usecols=["model_family", "outer_test_subject", "rep", "member", "n_unique_subjects", "n_train_windows"])
    mem = mem.drop_duplicates()
    ens = pd.read_csv(results / "rq4" / "ensemble_metrics.csv").groupby(["model_family", "condition"])["macro_f1"].mean()
    full = pd.read_csv(results / "compare" / "participant_metrics.csv").groupby(["model_family", "input_mode"])["macro_f1"].mean()
    feats = pd.read_csv(results / "advanced" / "features_adv.csv", usecols=["subject"])
    full_windows = (len(feats) - feats.subject.value_counts()).mean()  # mean outer-training windows
    rows = []
    for fam in FAMILIES:
        m = mem[mem.model_family == fam]
        rows.append({
            "model_family": fam,
            "member_unique_subjects_mean": m["n_unique_subjects"].mean(),
            "member_unique_subjects_min": m["n_unique_subjects"].min(),
            "member_train_windows_mean": m["n_train_windows"].mean(),
            "full_unique_subjects": 14, "full_train_windows_mean": full_windows,
            "E1_member": ens[(fam, "E1")], "EDA_full": full[(fam, "eda")],
            "B1_member": ens[(fam, "B1")], "BVP_full": full[(fam, "bvp")],
            "EDAx2": ens[(fam, "EDAx2")], "BVPx2": ens[(fam, "BVPx2")],
            "EDA+BVP_members": ens[(fam, "EDA+BVP_main")], "PF_full": full[(fam, "prediction_fusion")],
        })
    T = pd.DataFrame(rows)
    T.to_csv(out / "budget_table.csv", index=False)

    rv = ReportValues()
    for r in T[T.model_family.isin(["advanced", "baseline_lr"])].to_dict("records"):
        for k in ("member_train_windows_mean", "full_train_windows_mean", "member_unique_subjects_mean",
                  "E1_member", "EDA_full"):
            rv.add("Table 3 / §6.4", f"{r['model_family']} {k}", r[k])
    rv.write(out)
    print(T.round(3).T.to_string())


if __name__ == "__main__":
    main()
