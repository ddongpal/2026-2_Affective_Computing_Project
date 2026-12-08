"""E1 + E2: extract Advanced features, train 4 families with LOSO, compare.

Usage (repository root):
    /opt/conda/envs/myenv/bin/python -m wesad_advanced.core.train --data-root WESAD
Outputs:
    results/advanced/features_adv.csv
    results/<family>/{predictions,participant_metrics,summary,fusion_deltas,
                      condition_errors,error_overlap,tuning_log,inner_oof}.csv,
                      splits.json, models/<subject>_<mode>.joblib
    results/compare/*.csv   (all families in one summarize_predictions call)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # parallelism is across jobs

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from wesad_starter.data import EXPECTED_SUBJECTS
from wesad_starter.evaluation import summarize_predictions, validate_feature_table

from .features import ADV_FEATURE_COLUMNS, build_advanced_tables
from .models import (
    FAMILIES, TRAINED_MODES, inner_cv_job, outer_fit_predict, outer_subjects,
    prediction_rows, select_config,
)

SUMMARY_KEYS = ("participant_metrics", "summary", "fusion_deltas", "condition_errors", "error_overlap")


def load_features(data_root: Path | None, cache: Path, subjects) -> pd.DataFrame:
    if cache.is_file():
        f = pd.read_csv(cache)
        if set(f["subject"]) == set(subjects):
            return f
    if data_root is None:
        raise SystemExit(f"{cache} missing; pass --data-root")
    parts = Parallel(n_jobs=min(15, len(subjects)))(
        delayed(build_advanced_tables)(data_root, (s,)) for s in subjects)
    manifest = pd.concat([p[0] for p in parts], ignore_index=True)
    f = pd.concat([p[1] for p in parts], ignore_index=True).loc[:, list(ADV_FEATURE_COLUMNS)]
    cache.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(cache, index=False)
    manifest.to_csv(cache.with_name("window_manifest_adv.csv"), index=False)
    return f


def run_family(name: str, f: pd.DataFrame, out: Path, n_jobs: int) -> pd.DataFrame:
    fam = FAMILIES[name]
    subjects = outer_subjects(f)
    out.mkdir(parents=True, exist_ok=True)
    (out / "models").mkdir(exist_ok=True)
    t0 = time.perf_counter()
    jobs = [(s, m, c) for s in subjects for m in TRAINED_MODES for c in range(len(fam.grid))]
    results = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(inner_cv_job)(fam, f[f["subject"] != s].reset_index(drop=True), s, m, c)
        for s, m, c in jobs)
    tuning, oof = [], []
    for r in results:
        oof.append(r.pop("oof"))
        tuning.append({**{k: v for k, v in r.items() if k != "config"}, **r["config"]})
    tuning = pd.DataFrame(tuning)
    tuning["selected"] = False
    preds, folds, timing = [], [], []
    for s in subjects:
        train, test = f[f["subject"] != s], f[f["subject"] == s]
        probs = {}
        for m in TRAINED_MODES:
            sub = tuning[(tuning.outer_test_subject == s) & (tuning.input_mode == m)]
            cid = select_config(sub.to_dict("records"))
            tuning.loc[sub.index[sub.config_id == cid], "selected"] = True
            pipe, probs[m], secs, warn = outer_fit_predict(fam, train, test, m, cid)
            joblib.dump(pipe, out / "models" / f"{s}_{m}.joblib")
            timing.append({"outer_test_subject": s, "input_mode": m, "config_id": cid,
                           "fit_seconds": secs, "convergence_warnings": warn})
        probs["prediction_fusion"] = (probs["eda"] + probs["bvp"]) / 2.0
        preds.append(prediction_rows(name, test, probs))
        folds.append({"outer_test_subject": s, "train_subjects": outer_subjects(train),
                      "test_subjects": [s], "n_train_windows": len(train), "n_test_windows": len(test)})
    preds = pd.concat(preds, ignore_index=True)
    summary = summarize_predictions(preds)
    preds.to_csv(out / "predictions.csv", index=False)
    for k in SUMMARY_KEYS:
        summary[k].to_csv(out / f"{k}.csv", index=False)
    tuning.to_csv(out / "tuning_log.csv", index=False)
    pd.concat(oof, ignore_index=True).to_csv(out / "inner_oof.csv", index=False)
    pd.DataFrame(timing).to_csv(out / "outer_fit_log.csv", index=False)
    (out / "splits.json").write_text(json.dumps({
        "protocol": "LOSO", "inner": "LOSO over outer-training participants",
        "family": name, "grid": fam.grid, "subjects": subjects, "folds": folds}, indent=2))
    print(f"[{name}] done in {time.perf_counter() - t0:.1f}s", flush=True)
    return preds


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path)
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--families", nargs="+", default=list(FAMILIES))
    ap.add_argument("--subjects", nargs="+", default=list(EXPECTED_SUBJECTS))
    ap.add_argument("--n-jobs", type=int, default=48)
    ap.add_argument("--quiet-metrics", action="store_true", help="smoke test: do not print scores")
    a = ap.parse_args(argv)
    f = load_features(a.data_root, a.results / "advanced" / "features_adv.csv", a.subjects)
    validate_feature_table(f)  # metadata/grid checks on the shared columns
    nan_rate = f.drop(columns=list(f.columns[:6])).isna().mean()
    nan_rate.rename("nan_rate").to_csv(a.results / "advanced" / "feature_nan_rate.csv")
    all_preds = [run_family(n, f, a.results / n, a.n_jobs) for n in a.families]
    combined = pd.concat(all_preds, ignore_index=True)
    summary = summarize_predictions(combined)  # cross-family identical-window check
    out = a.results / "compare"
    out.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out / "predictions.csv", index=False)
    for k in SUMMARY_KEYS:
        summary[k].to_csv(out / f"{k}.csv", index=False)
    if "baseline_lr" in a.families and set(a.subjects) == set(EXPECTED_SUBJECTS):
        ref = pd.read_csv("results/baseline/predictions.csv")
        mine = combined[combined.model_family == "baseline_lr"]
        key = ["input_mode", "window_id"]
        m = ref.merge(mine, on=key, suffixes=("_ref", ""))
        assert len(m) == len(ref) and (m.y_pred_ref == m.y_pred).all(), "baseline_lr mismatch"
        print(f"baseline_lr matches provided predictions (max |dp| = "
              f"{np.abs(m.p_stress_ref - m.p_stress).max():.2e})")
    if not a.quiet_metrics:
        print(summary["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
