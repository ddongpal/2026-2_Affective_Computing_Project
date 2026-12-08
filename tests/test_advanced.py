"""Checks for the team code in wesad_advanced/ (synthetic signals + the saved results)."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from wesad_advanced.analysis.rq2 import seed_for
from wesad_advanced.analysis.rq3 import choose_w
from wesad_advanced.core.features import (
    ADV_BVP_FEATURES, ADV_EDA_FEATURES, BVP_PHYSIO, EDA_PHYSIO, advanced_subject_features,
    bvp_physio_features, eda_physio_features,
)
from wesad_advanced.core.models import FAMILIES, GBM_GRID, select_config
from wesad_advanced.utils.stats import floor_f1
from wesad_starter.data import METADATA_COLUMNS

ROOT = Path(__file__).resolve().parents[1]

# The three pre-registered files were moved from project/ after their SHA-256 was recorded in
# results/preregistration.json. Only these import lines / the usage line changed; undoing them
# must give back the recorded bytes exactly, so the logic is the pre-registered one.
RENAMED = {
    "wesad_advanced/core/features.py": ("project/features_adv.py", []),
    "wesad_advanced/core/models.py": ("project/models_adv.py", [
        ("from .features import ", "from .features_adv import ")]),
    "wesad_advanced/core/train.py": ("project/run_e1e2.py", [
        ("from .features import ", "from .features_adv import "),
        ("from .models import (", "from .models_adv import ("),
        ("-m wesad_advanced.core.train ", "-m project.run_e1e2 ")]),
}
ABS_PATH = re.compile(r"(/home/|/root/|/Users/|/opt/conda|[A-Z]:\\\\Users)")


def test_preregistered_code_unchanged():
    recorded = json.loads((ROOT / "results" / "preregistration.json").read_text())["sha256"]
    for new, (old, edits) in RENAMED.items():
        text = (ROOT / new).read_text()
        for now, before in edits:
            assert text.count(now) == 1, f"{new}: expected exactly one '{now}'"
            text = text.replace(now, before)
        assert hashlib.sha256(text.encode()).hexdigest() == recorded[old], f"{new} differs from pre-registered {old}"


def test_no_metadata_in_model_inputs():
    for fam in FAMILIES.values():
        for mode in ("eda", "bvp", "feature_fusion"):
            assert not set(fam.columns(mode)) & set(METADATA_COLUMNS)


def test_feature_dimensions():
    assert len(ADV_EDA_FEATURES) == 16 and len(ADV_BVP_FEATURES) == 15


def test_synthetic_heart_rate_recovered():
    fs, hr = 64, 72.0
    t = np.arange(60 * fs) / fs
    # inverted pulse-like waveform (detector works on -BVP)
    bvp = -np.sin(2 * np.pi * hr / 60 * t) ** 21
    f = bvp_physio_features(bvp)
    assert abs(f["bvp_hr_mean"] - hr) < 2.0
    assert f["bvp_valid_beat_ratio"] > 0.9


def test_failures_become_nan_not_dropped():
    bad = np.full(240, np.nan)
    assert all(np.isnan(v) for v in eda_physio_features(bad).values())
    assert all(np.isnan(v) for v in bvp_physio_features(np.full(3840, np.nan)).values())


def test_noise_does_not_change_windows():
    rng = np.random.default_rng(0)
    n = 5 * 60
    labels = np.repeat([1, 2, 3, 1, 2], 60 * 700)
    eda = rng.random(n * 4) + 1
    bvp = rng.standard_normal(n * 64)
    _, a = advanced_subject_features("S2", eda, bvp, labels)
    _, b = advanced_subject_features("S2", eda, bvp + 5 * rng.standard_normal(bvp.size), labels)
    assert a["window_id"].tolist() == b["window_id"].tolist()
    pd.testing.assert_frame_equal(a[list(ADV_EDA_FEATURES)], b[list(ADV_EDA_FEATURES)])


def test_selection_tie_breaks():
    scores = [{"config_id": i, "inner_score": 0.8} for i in range(len(GBM_GRID))]
    assert select_config(scores) == 0
    assert choose_w({0.4: 0.9, 0.6: 0.9, 0.5: 0.8}) == 0.4
    assert choose_w({0.3: 0.9, 0.5: 0.9}) == 0.5


def test_noise_seeds_unique():
    seeds = {seed_for(l, s, r) for l in (1, 2) for s in range(15) for r in range(5)}
    assert len(seeds) == 2 * 15 * 5


# ---------------------------------------------------------------- exploratory analyses (X1-X3)
from wesad_advanced.supplementary.x1_rq2_mechanism import kept_ibis  # noqa: E402
from wesad_advanced.supplementary.x2_calibration import apply_platt, ece, fit_platt  # noqa: E402
from wesad_advanced.supplementary.x3_dominance import dominance  # noqa: E402


def test_floor_f1_equals_all_stress_prediction():
    from sklearn.metrics import f1_score
    y = np.array([1] * 10 + [0] * 23)
    ref = f1_score(y, np.ones_like(y), labels=[0, 1], average="macro", zero_division=0)
    assert abs(floor_f1(len(y), int(y.sum())) - ref) < 1e-12


def test_kept_ibis_matches_feature_extractor():
    fs, hr = 64, 66.0
    t = np.arange(60 * fs) / fs
    bvp = -np.sin(2 * np.pi * hr / 60 * t) ** 21
    ibi = kept_ibis(bvp)
    assert abs(np.mean(60000.0 / ibi) - bvp_physio_features(bvp)["bvp_hr_mean"]) < 1e-9


def test_platt_is_monotone_and_learned_only_from_given_data():
    rng = np.random.default_rng(0)
    p = rng.random(300)
    y = (rng.random(300) < p).astype(int)
    a, b = fit_platt(p, y)
    q = apply_platt(np.sort(p), a, b)
    assert a > 0 and np.all(np.diff(q) >= 0)
    assert 0 <= ece(q, y[np.argsort(p)]) <= 1


def test_dominance_index_bounds():
    p_e, p_b = np.array([0.0, 1.0]), np.array([1.0, 0.0])
    assert dominance(p_e, p_e, p_b) == 1.0       # FF identical to EDA
    assert dominance(p_b, p_e, p_b) == -1.0      # FF identical to BVP
    assert dominance((p_e + p_b) / 2, p_e, p_b) == 0.0


def test_no_absolute_local_paths_in_results():
    """Submitted outputs must not leak local machine paths."""
    root = ROOT / "results"
    leaks = [str(p) for p in root.rglob("*")
             if p.suffix in {".csv", ".json", ".md"} and "models" not in p.parts
             and p.stat().st_size < 50_000_000 and ABS_PATH.search(p.read_text(errors="ignore"))]
    assert not leaks, leaks
