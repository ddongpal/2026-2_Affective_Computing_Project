"""E1/E2 model families, participant-level inner tuning, and outer LOSO.

Leakage rules (EXPERIMENT_PLAN.md §1, TODO §2):
* outer test participant never enters imputation, scaling, tuning, or refit;
* hyperparameters are chosen by inner LOSO over the 14 outer-training
  participants (``iter_inner_subject_splits``), scored by the mean of
  per-participant Macro-F1;
* feature columns are listed explicitly (no metadata columns);
* threshold is fixed at 0.5.
"""

from __future__ import annotations

import itertools
import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from wesad_starter.evaluation import (
    INPUT_MODES, META_COLUMNS, THRESHOLD, iter_inner_subject_splits, make_baseline, subject_order,
)
from wesad_starter.features import BVP_FEATURES, EDA_FEATURES

from .features import ADV_BVP_FEATURES, ADV_EDA_FEATURES

GBM_GRID = [
    {"max_depth": d, "learning_rate": lr, "max_iter": it}
    # tie-break order = list order: fewer iterations, shallower, smaller step first
    for it, d, lr in itertools.product((100, 300), (3, 5), (0.05, 0.1))
]


def make_gbm(max_depth: int, learning_rate: float, max_iter: int) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("classifier", HistGradientBoostingClassifier(
            max_depth=max_depth, learning_rate=learning_rate, max_iter=max_iter,
            class_weight="balanced", early_stopping=False, random_state=42,
        )),
    ])


def _lr_factory(**_):
    return make_baseline()


@dataclass(frozen=True)
class Family:
    name: str
    eda: tuple
    bvp: tuple
    factory: callable
    grid: list = field(default_factory=lambda: [{}])

    def columns(self, mode: str) -> list[str]:
        return {"eda": list(self.eda), "bvp": list(self.bvp),
                "feature_fusion": list(self.eda) + list(self.bvp)}[mode]


FAMILIES = {
    "baseline_lr": Family("baseline_lr", EDA_FEATURES, BVP_FEATURES, _lr_factory),
    "abl_lr_physio": Family("abl_lr_physio", ADV_EDA_FEATURES, ADV_BVP_FEATURES, _lr_factory),
    "abl_gbm_base": Family("abl_gbm_base", EDA_FEATURES, BVP_FEATURES, make_gbm, GBM_GRID),
    "advanced": Family("advanced", ADV_EDA_FEATURES, ADV_BVP_FEATURES, make_gbm, GBM_GRID),
}
TRAINED_MODES = ("eda", "bvp", "feature_fusion")


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0))


def per_subject_mean_f1(subjects, y_true, prob, threshold: float = THRESHOLD) -> float:
    d = pd.DataFrame({"s": np.asarray(subjects), "y": np.asarray(y_true),
                      "p": (np.asarray(prob) >= threshold).astype(int)})
    return float(np.mean([macro_f1(g["y"], g["p"]) for _, g in d.groupby("s")]))


def _fit(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> tuple[Pipeline, int]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        pipe.fit(X, y)
    return pipe, sum(issubclass(w.category, ConvergenceWarning) for w in caught)


def positive_proba(pipe: Pipeline, X: pd.DataFrame) -> np.ndarray:
    return pipe.predict_proba(X)[:, int(np.flatnonzero(pipe.classes_ == 1)[0])]


def inner_cv_job(family: Family, train: pd.DataFrame, outer_subject: str, mode: str,
                 config_id: int) -> dict:
    """Inner LOSO for one (outer fold, mode, config). Returns OOF rows + score."""
    config = family.grid[config_id]
    cols = family.columns(mode)
    groups = train["subject"].to_numpy()
    oof = np.full(len(train), np.nan)
    warn = 0
    for tr, va in iter_inner_subject_splits(groups, outer_subject):
        pipe, w = _fit(family.factory(**config), train.iloc[tr][cols], train.iloc[tr]["y_true"])
        warn += w
        oof[va] = positive_proba(pipe, train.iloc[va][cols])
    score = per_subject_mean_f1(groups, train["y_true"], oof)
    rows = pd.DataFrame({
        "model_family": family.name, "outer_test_subject": outer_subject, "input_mode": mode,
        "config_id": config_id, "inner_val_subject": groups,
        "window_id": train["window_id"].to_numpy(), "y_true": train["y_true"].to_numpy(),
        "p_stress": oof,
    })
    return {"outer_test_subject": outer_subject, "input_mode": mode, "config_id": config_id,
            "config": config, "inner_score": score, "convergence_warnings": warn, "oof": rows}


def select_config(scores: list[dict]) -> int:
    """Highest inner score; ties (1e-12) resolved by grid order (simpler first)."""
    best = max(s["inner_score"] for s in scores)
    return min(s["config_id"] for s in scores if s["inner_score"] >= best - 1e-12)


def outer_fit_predict(family: Family, train: pd.DataFrame, test: pd.DataFrame, mode: str,
                      config_id: int) -> tuple[Pipeline, np.ndarray, float, int]:
    cols = family.columns(mode)
    t0 = time.perf_counter()
    pipe, warn = _fit(family.factory(**family.grid[config_id]), train[cols], train["y_true"])
    return pipe, positive_proba(pipe, test[cols]), time.perf_counter() - t0, warn


def prediction_rows(family_name: str, test: pd.DataFrame, probs: dict[str, np.ndarray]) -> pd.DataFrame:
    out = []
    for mode in INPUT_MODES:
        rows = test[list(META_COLUMNS)].copy()
        rows["model_family"] = family_name
        rows["input_mode"] = mode
        rows["outer_test_subject"] = test["subject"].to_numpy()
        rows["p_stress"] = probs[mode]
        rows["decision_threshold"] = THRESHOLD
        rows["y_pred"] = (probs[mode] >= THRESHOLD).astype(int)
        out.append(rows)
    return pd.concat(out, ignore_index=True)


def outer_subjects(features: pd.DataFrame) -> list[str]:
    return subject_order(features["subject"].tolist())
