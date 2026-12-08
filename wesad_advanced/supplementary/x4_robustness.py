"""X4 (exploratory, not used for RQ verdicts): leave-one-participant-out sensitivity.

For key paired contrasts, the mean participant-level delta is recomputed 15
times with one participant removed. Also checks whether any pre-registered
decision criterion would flip. Verdicts are NOT changed by this analysis.

    python -m wesad_advanced.supplementary.x4_robustness
Outputs: results/x4_jackknife/ (+ report_values.csv)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..utils.report import ReportValues

MODES = ["eda", "bvp", "feature_fusion", "prediction_fusion"]


def contrasts(results: Path) -> dict[str, pd.Series]:
    pm = pd.read_csv(results / "compare" / "participant_metrics.csv").pivot_table(
        index="subject", columns=["model_family", "input_mode"], values="macro_f1")
    adv = pm["advanced"]
    c = {f"Advanced - baseline_lr [{m}]": adv[m] - pm[("baseline_lr", m)] for m in MODES}
    c.update({"RQ1 FF - EDA": adv["feature_fusion"] - adv["eda"],
              "RQ1 FF - BVP": adv["feature_fusion"] - adv["bvp"],
              "RQ1 PF - EDA": adv["prediction_fusion"] - adv["eda"],
              "RQ1 PF - BVP": adv["prediction_fusion"] - adv["bvp"]})
    rq3 = pd.read_csv(results / "rq3" / "participant_rq3_advanced.csv").set_index("subject")
    c["RQ3 PF w* - PF 0.5"] = rq3["delta"]
    e = pd.read_csv(results / "rq4" / "ensemble_metrics.csv")
    e = e[e.model_family == "advanced"].pivot(index="subject", columns="condition", values="macro_f1")
    c.update({"RQ4 EDAx2 - E1": e["EDAx2"] - e["E1"], "RQ4 BVPx2 - B1": e["BVPx2"] - e["B1"],
              "RQ4 EDA+BVP - EDAx2": e["EDA+BVP_main"] - e["EDAx2"],
              "RQ4 EDA+BVP - BVPx2": e["EDA+BVP_main"] - e["BVPx2"]})
    return c


# pre-registered decision criteria (report Table 1), as functions of the mean delta
CRITERIA = {
    "RQ1(a) FF - EDA > 0": ("RQ1 FF - EDA", lambda m: m > 0),
    "RQ1(a) FF - BVP > 0": ("RQ1 FF - BVP", lambda m: m > 0),
    "RQ1(a) PF - EDA > 0": ("RQ1 PF - EDA", lambda m: m > 0),
    "RQ1(a) PF - BVP > 0": ("RQ1 PF - BVP", lambda m: m > 0),
    "RQ3(a) |PF w* - PF 0.5| < 0.02": ("RQ3 PF w* - PF 0.5", lambda m: abs(m) < 0.02),
    "RQ4(a) EDAx2 - E1 < 0.02": ("RQ4 EDAx2 - E1", lambda m: m < 0.02),
    "RQ4(a) BVPx2 - B1 < 0.02": ("RQ4 BVPx2 - B1", lambda m: m < 0.02),
    "RQ4(b) EDA+BVP > EDAx2": ("RQ4 EDA+BVP - EDAx2", lambda m: m > 0),
    "RQ4(c) EDA+BVP > BVPx2": ("RQ4 EDA+BVP - BVPx2", lambda m: m > 0),
}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    results, out = args.results, args.results / "x4_jackknife"
    out.mkdir(parents=True, exist_ok=True)
    C = contrasts(results)
    rows, flips = [], []
    for name, d in C.items():
        assert len(d) == 15
        loo = pd.Series({s: d.drop(s).mean() for s in d.index})
        full = d.mean()
        sign_flip = [s for s, v in loo.items() if (v > 0) != (full > 0) and abs(v) > 1e-12]
        rows.append({"contrast": name, "mean_full": full, "jk_min": loo.min(), "jk_max": loo.max(),
                     "jk_min_subject_removed": loo.idxmin(), "jk_max_subject_removed": loo.idxmax(),
                     "sign_flip_when_removed": ";".join(sign_flip)})
    J = pd.DataFrame(rows)
    J.to_csv(out / "jackknife.csv", index=False)
    for crit, (name, rule) in CRITERIA.items():
        d = C[name]
        full = rule(d.mean())
        changed = [s for s in d.index if rule(d.drop(s).mean()) != full]
        flips.append({"criterion": crit, "met_full": full, "flips_when_removed": ";".join(changed),
                      "n_flipping_subjects": len(changed)})
    F = pd.DataFrame(flips)
    F.to_csv(out / "criteria_flip.csv", index=False)

    rv = ReportValues()
    adv = J[J.contrast.str.startswith("Advanced - baseline_lr")]
    rv.add("§5.1", "Advanced - baseline_lr [eda, bvp, prediction_fusion]: smallest leave-one-out mean",
           adv[~adv.contrast.str.contains("feature_fusion")]["jk_min"].min())
    for r in J.itertuples():
        rv.add("§5.1 / §8.2", f"{r.contrast}: sign flips when removed", r.sign_flip_when_removed or "none")
    for r in F.itertuples():
        rv.add("§6.1 / §6.3 / §6.4 / §8.2", f"{r.criterion}: flips when removed", r.flips_when_removed or "none")
    rv.write(out)
    print(J.round(3).to_string(index=False))
    print(F.to_string(index=False))


if __name__ == "__main__":
    main()
