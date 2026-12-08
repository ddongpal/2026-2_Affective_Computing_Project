#!/usr/bin/env bash
# Reproduce every team result in order (run from the repository root).
#   WESAD_ROOT=/path/to/WESAD bash wesad_advanced/run_all.sh
# Options (environment variables):
#   WESAD_ROOT  raw WESAD folder. Without it, the baseline reproduction (E0) and
#               the short-IBI part of X1 are skipped and the cached features in
#               results/ are used for everything else.
#   RECOMPUTE=1 delete the feature caches and extract them again from WESAD_ROOT.
#   PLOT=1      also save figures (results/<analysis>/fig_*).
set -euo pipefail
PY=${PYTHON:-python}
export OMP_NUM_THREADS=1
DATA=()
[[ -n "${WESAD_ROOT:-}" ]] && DATA=(--data-root "$WESAD_ROOT")
PLOT_FLAG=()
[[ "${PLOT:-0}" == "1" ]] && PLOT_FLAG=(--plot)
RQ2_FLAGS=()
if [[ "${RECOMPUTE:-0}" == "1" ]]; then
  [[ -n "${WESAD_ROOT:-}" ]] || { echo "RECOMPUTE=1 needs WESAD_ROOT" >&2; exit 1; }
  rm -f results/advanced/features_adv.csv results/advanced/window_manifest_adv.csv
  RQ2_FLAGS=(--recompute)
fi

# $PY -m pytest -q
if [[ -n "${WESAD_ROOT:-}" ]]; then                                       # E0: provided baseline
  $PY -m wesad_starter run --data-root "$WESAD_ROOT" --output-dir results/my_baseline
  $PY -m wesad_starter verify --output-dir results/my_baseline
fi
$PY -m wesad_advanced.core.train "${DATA[@]}"                              # E1/E2 (+ fold models)
$PY -m wesad_advanced.analysis.main_comparison "${PLOT_FLAG[@]}"           # E2 statistics
$PY -m wesad_advanced.analysis.rq1 "${PLOT_FLAG[@]}"                       # E3 / RQ1
$PY -m wesad_advanced.analysis.rq2 "${DATA[@]}" "${RQ2_FLAGS[@]}" "${PLOT_FLAG[@]}"  # E4 / RQ2
$PY -m wesad_advanced.analysis.rq3 "${PLOT_FLAG[@]}"                       # E5 / RQ3
$PY -m wesad_advanced.analysis.rq4 "${PLOT_FLAG[@]}"                       # E6 / RQ4
# exploratory analyses X1-X5 (added after the results; not used for RQ verdicts)
$PY -m wesad_advanced.supplementary.x1_rq2_mechanism "${DATA[@]}" "${PLOT_FLAG[@]}"
$PY -m wesad_advanced.supplementary.x2_calibration "${PLOT_FLAG[@]}"
$PY -m wesad_advanced.supplementary.x3_dominance "${PLOT_FLAG[@]}"
$PY -m wesad_advanced.supplementary.x4_robustness
$PY -m wesad_advanced.supplementary.x5_rq4_budget
