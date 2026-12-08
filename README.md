# When Does Wrist EDA–BVP Fusion Help Stress-Condition Classification? A WESAD Study

This repository contains the code and results for our ECE6081 Affective Computing (Inha University, Fall 2026) course project. We classify the experimental protocol condition (Stress vs. Baseline/Amusement) from wrist EDA (4 Hz) and BVP (64 Hz) of the 15 WESAD participants, and study when combining the two signals helps. The report and the CSV file for each experiment result can be found at the links.

**Team**: [Du-Hwan Hur](https://github.com/HurDuhwan), [DongHyun Kim](https://github.com/ddongpal), [Chanseop Park](https://github.com/sub0614)

## Update!

- **26.12.08**: Our repository was created!

## Overview

We compare two main models (plus two ablation models) under four input conditions: **EDA only**, **BVP only**, **feature fusion (FF)** (concatenated features, one classifier) and **prediction fusion (PF)** (mean of the EDA and BVP stress probabilities).

- **Baseline**: the course starter code (`wesad_starter/`): 7 statistical features per signal (mean, SD, min, max, median, IQR, slope) + Logistic Regression.
- **Advanced**: the 7 statistical features plus physiological event features (EDA 16 / BVP 15 dimensions) + HistGradientBoosting. EDA: SCL level/slope, SCR count/amplitude/area, first-derivative statistics. BVP: beat detection → HR, SDNN, RMSSD, signal-quality features (valid-beat ratio, cardiac-band power ratio) and spectral features. A 2×2 ablation (features × classifier) separates the effect of the features from that of the classifier. (**Improvement of Feature Extraction**)
- **Research questions**
  - **RQ1**: Does fusion help every participant, and is the gain related to non-overlapping (complementary) errors?
  - **RQ2**: What happens to fusion when Gaussian noise (SNR 10 / 0 dB) is added to the test participant's raw BVP, without retraining?
  - **RQ3**: Is the fixed 1:1 prediction weight appropriate, or does a weight learned with inner LOSO help?
  - **RQ4**: Is the fusion gain more than a same-signal two-model ensemble effect?
- **Protocol**: 513 non-overlapping, single-label 60-second windows, 15-fold leave-one-subject-out (LOSO), participant-level Macro-F1 as the main metric. Hyperparameters and fusion weights are selected only with inner LOSO inside the 14 training participants. The decision threshold is fixed at 0.5. Hypotheses, verdict criteria and the Advanced model were fixed before the results were seen.

## Prerequisites

- Linux x86_64 (WSL2 possible)
- Python 3.12.14
- CPU only (no GPU needed)

## Installation

1. **Clone repository**

   ```bash
   git clone "https://github.com/ddongpal/2026-2_Affective_Computing_Project.git"
   cd 2026-2_Affective_Computing_Project
   ```

2. **Create a virtual environment**

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install requirements.** `requirements.txt` pins the exact versions that produced the reported results (numpy 2.5.4, pandas 3.1.1, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2, pytest 9.2.0). The second line registers the starter code as a package.

   ```bash
   pip install -r requirements.txt
   # pip install -e . --no-deps  #  for using wesad-starter
   ```

## Data Preparation

Download **WESAD** (Schmidt et al., ICMI 2018) from the [course link (WESAD.zip, about 2.25 GB)](https://drive.google.com/file/d/14oqZSredIiGFY_tcMJ4C_TXWln7qguzl/view?usp=sharing) or the [official page](https://kristofvl.github.io/usi/data_wesad.html). The raw data is not included in this repository because of its license.

Unzip it at the repository root and point `WESAD_ROOT` to the folder that directly contains `S2`, `S3`, …:

```bash
unzip WESAD.zip -d .
export WESAD_ROOT=WESAD
```

```
WESAD/          ← WESAD_ROOT
├── S2/S2.pkl
├── S3/S3.pkl
├── ...
└── S17/S17.pkl  (S2–S11, S13–S17: 15 participants)
```

Only `signal["wrist"]["EDA"]`, `signal["wrist"]["BVP"]` and `label` are used. Labels are mapped as Baseline → 0, Stress → 1, Amusement → 0; windows with other labels are excluded.

## Run

Run every command from the repository root.

### Full pipeline

```bash
WESAD_ROOT=WESAD bash wesad_advanced/run_all.sh
```

This runs: baseline reproduction → feature extraction and training → main comparison → RQ1–RQ4 → X1–X5.

| Option | Effect |
|---|---|
| `WESAD_ROOT=<path>` | Use the raw data (baseline reproduction and X1 short-interval analysis) |
| `RECOMPUTE=1` | Delete the feature caches and re-extract everything from raw data (needs `WESAD_ROOT`) |
| `PLOT=1` | Also save the figures |
| `PYTHON=<path>` | Use a different Python interpreter |

Example: `PLOT=1 WESAD_ROOT=WESAD bash wesad_advanced/run_all.sh`

### Train

```bash
python -m wesad_advanced.core.train
```

This trains the four models (baseline, Advanced, and the two ablations) under the four conditions with 15-fold LOSO, and saves the predictions to `results/<model>/` and `results/compare/`. It uses the feature cache when it exists. If the feature cache is missing, supply the optional `--data-root` argument to extract features from the raw data:

```bash
python -m wesad_advanced.core.train --data-root "$WESAD_ROOT"
```

The default full training run compares its baseline predictions with `results/baseline/predictions.csv`. To reproduce the starter baseline separately in `results/my_baseline/`:

```bash
python -m wesad_starter run --data-root "$WESAD_ROOT" --output-dir results/my_baseline
```

`results/my_baseline/` contains the results of rerunning the starter code from the raw WESAD data. Among the training outputs, `results/baseline_lr/` contains the same baseline run through the team’s experiment pipeline, including the files needed for comparison with the other models and for subsequent analyses. The two sets of results can also be compared to check reproducibility.

### Analysis

Each analysis reads existing results and saves CSV files to its own folder. Run the commands in the order listed after training: later analyses may depend on earlier outputs. RQ2 needs the trained model files and, if `results/rq2/features_noise.csv` is missing, the raw data:

```bash
python -m wesad_advanced.analysis.rq2 --data-root "$WESAD_ROOT"
```

Add `--plot` to save figures for the analyses that support it; X4 and X5 do not accept this option. For X1, `--data-root "$WESAD_ROOT"` is optional and enables the short-interval analysis.

| Module | Analysis | Output |
|---|---|---|
| `python -m wesad_advanced.analysis.main_comparison` | Model effect, 2×2 ablation, fusion effect, errors per condition | `results/stats/` |
| `python -m wesad_advanced.analysis.rq1` | RQ1: fusion gain vs. complementary errors, participants who got worse | `results/rq1/` |
| `python -m wesad_advanced.analysis.rq2` | RQ2: BVP noise (needs the model files saved by `core.train`) | `results/rq2/` |
| `python -m wesad_advanced.analysis.rq3` | RQ3: learned fusion weight vs. 0.5 | `results/rq3/` |
| `python -m wesad_advanced.analysis.rq4` | RQ4: EDA×2, BVP×2 and EDA+BVP ensembles | `results/rq4/` |
| `python -m wesad_advanced.supplementary.x1_rq2_mechanism [--data-root "$WESAD_ROOT"]` | X1: why noise raised the detected HR | `results/x1_rq2_mechanism/` |
| `python -m wesad_advanced.supplementary.x2_calibration` | X2: prediction fusion after Platt calibration | `results/x2_calibration/` |
| `python -m wesad_advanced.supplementary.x3_dominance` | X3: how much feature fusion follows one signal | `results/x3_dominance/` |
| `python -m wesad_advanced.supplementary.x4_robustness` | X4: leave-one-participant-out robustness of the conclusions | `results/x4_jackknife/` |
| `python -m wesad_advanced.supplementary.x5_rq4_budget` | X5: training budget of the RQ4 ensemble members | `results/x5_rq4_budget/` |

- Every analysis also writes **`report_values.csv`** (`ref`, `item`, `value`): each number quoted in the report, before rounding, tagged with its table or section number in the report.
- Figures (`fig_*.pdf` / `fig_*.png`) are regenerable and not committed.
- The X1–X5 analyses were added after seeing the results and are not used for the RQ verdicts.

## Project Structure

```
wesad_starter/          Course starter code (used as is, not modified)
wesad_advanced/         Our code directory
├── run_all.sh          Full pipeline
├── core/               Advanced features, models and training
├── analysis/           Main comparison and RQ1–RQ4
├── supplementary/      Exploratory analyses X1–X5
└── utils/              Statistics, report values, plotting style
tests/                  Unit tests (starter tests, including our test_advanced.py)
results/                results directory (baseline/, my_baseline, etc.)
```

## Evaluation

All results were produced on CPU (Linux x86_64). Values are participant Macro-F1, mean ± SD over the 15 participants.

**Table 1.** Macro-F1 of each model under the four conditions

| Model | EDA | BVP | Feature fusion | Prediction fusion |
|---|---|---|---|---|
| Baseline (statistical + LR) | 0.644 ± 0.215 | 0.728 ± 0.132 | 0.782 ± 0.158 | 0.782 ± 0.149 |
| **Advanced (event + HGB)** | **0.789 ± 0.152** | 0.848 ± 0.138 | 0.793 ± 0.178 | **0.860 ± 0.144** |
| Ablation: event + LR | 0.780 ± 0.161 | **0.881 ± 0.115** | **0.888 ± 0.077** | 0.891 ± 0.080 |
| Ablation: statistical + HGB | 0.706 ± 0.203 | 0.712 ± 0.127 | 0.717 ± 0.161 | 0.785 ± 0.139 |

- Advanced improved over the baseline in all four conditions (BVP +0.120, Holm-corrected p = 0.026).
- The improvement came from the **features**, not the classifier: the feature effect was positive in all 8 cells of the 2×2 ablation (+0.074 to +0.153), while the classifier effect was near zero or negative. Event features + LR scored highest, but we kept Advanced as the main model to avoid post-hoc selection.

**Table 2.** Research question verdicts

| RQ | Verdict | Key result |
|---|---|---|
| RQ1 | Partially supported | With Advanced, every fusion comparison had participants who got worse. The fusion gain correlated with complementary errors only for PF − EDA (ρ = +0.51). |
| RQ2 | Partially supported | At 10 dB, BVP already dropped sharply and both fusions fell below EDA alone. At 0 dB, BVP predicted every window as Stress. |
| RQ3 | Partially supported | The learned weight was not better than 0.5 (Advanced Δ = −0.027). |
| RQ4 | Partially supported | For the baseline, EDA+BVP beat both same-signal ensembles. For Advanced, it beat EDA×2 but not BVP×2. |

In this setting, the performance gain came from better single-signal features rather than from fusion. The conclusions are limited to protocol-condition classification, and with n = 15 all p-values are indicative only. See the report for the full results.

## References

- P. Schmidt, A. Reiss, R. Duerichen, C. Marberger, K. Van Laerhoven, "Introducing WESAD, a multimodal dataset for wearable stress and affect detection," Proc. ACM ICMI, 2018. [doi:10.1145/3242969.3242985](https://doi.org/10.1145/3242969.3242985)


## License

This repository is released under the MIT license as found in the [LICENSE](https://github.com/ddongpal/2026-2_Affective_Computing_Project/blob/main/LICENSE) file.

## Acknowledgement

I would like to express my deepest gratitude to Professor [Byung Hyung Kim](https://github.com/bhyungk), who guided this project and provided the [baseline code](https://github.com/bhyungk/ECE6081-CourseProject) on which our work is built.
