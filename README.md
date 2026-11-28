# Spinal Anesthesia Hypotension

Machine-learning pipeline for the **pre-induction prediction of post-spinal
hypotension in cesarean delivery**. This is the reference implementation of the
machine-learning analysis in:

> Yavuzel S, Özdemir OB, Er Öztaş Y, Öz E, Çağan M, Akça B, Kılıçaslan B.
> *Pre-induction machine learning prediction of post-spinal hypotension in
> cesarean delivery: Algorithm benchmark and incremental value of serum
> syndecan-1.* Manuscript submitted for publication.

Nine supervised learning algorithms are benchmarked under four feature-reduction
schemes on one fixed stratified 10-fold cross-validation split, for two parallel
predictor sets, **with** and **without** serum syndecan-1. Every
(model, predictor set, fold, feature mode) combination runs as an independent
process, so the full grid parallelises trivially on a cluster.

---

## Highlights

- **Identical fold partitions** for every algorithm, feature mode and predictor
  set, so all comparisons are paired.
- **Hyperparameters are optimised inside each training fold.** Optuna (TPE)
  searches on a stratified inner split of the training fold. The validation fold
  is used once, to evaluate the final model.
- **No information leakage.** Imputation, feature selection, PCA and scaling are
  fitted on training data only.
- **Metrics reported in the study:** AUROC and AUPRC for discrimination, and the
  Brier score for overall accuracy. Each is reported as mean ± SD across folds,
  with ΔAUROC and ΔAUPRC relative to the full-feature model.
- **Reproducible.** Every random seed is fixed at 42: the folds, the inner split,
  the Optuna sampler, every estimator, mutual information and PyTorch.

## Study at a glance

| | |
| --- | --- |
| Design | Prospective, single-center observational cohort (Hacettepe University Hospital, Ankara, February–December 2023) |
| Population | Healthy term parturients undergoing elective cesarean delivery under spinal or combined spinal–epidural anesthesia (n = 370) |
| Outcome | Post-spinal hypotension within 15 min of intrathecal injection: MAP ≤ 65 mmHg, SBP < 80 mmHg, SBP < 75% of baseline, or symptoms attributable to hypotension |
| Predictors | 122 candidate predictors available at or before intrathecal injection: demographic, preoperative clinical, routine laboratory (including serum syndecan-1), comorbidities, chronic medications and procedural |
| Registration | ClinicalTrials.gov [NCT06158542](https://clinicaltrials.gov/study/NCT06158542) |
| Ethics | Hacettepe University Non-Interventional Clinical Research Ethics Committee, GO 22/1285 (Decision 2023/01-47) |

Results are reported in the paper.

---

## How it works

```mermaid
flowchart TD
    D["Dataset<br/>(one row per patient)"] --> S["Stratified 10-fold split<br/>seed 42, cached and reused by every experiment"]
    S --> TR["Training fold (9/10)"]
    S --> VA["Validation fold (1/10)"]
    TR --> IS["Stratified inner split of the training fold<br/>80% inner training / 20% inner validation"]
    IS --> OPT["Optuna TPE search (80–200 trials)<br/>preprocessing + model fitted on inner training,<br/>trial scored by AUROC on inner validation"]
    OPT --> RF["Refit the best configuration<br/>on the training fold"]
    RF --> EV["Evaluate once on the validation fold<br/>AUROC · AUPRC · Brier score"]
    VA --> EV
    EV --> AG["Aggregate across folds<br/>mean ± SD, ΔAUROC / ΔAUPRC vs full-feature model"]
```

**Fixed fold partitions.** The stratified 10-fold split is generated once and
cached in `fold_splits/`. Both predictor sets share the same patients in every
fold.

**Hyperparameter optimisation within each training fold.** Each training fold
is split once, stratified, into an inner training set (80%) and an inner
validation set (20%). The split depends only on the outcome labels and the seed,
so it is the same for every algorithm, feature mode and predictor set. For every
Optuna trial, the preprocessing and the model are fitted on the inner training
set and scored by AUROC on the inner validation set.

**Refit.** The best configuration is refitted on the whole training fold,
including its preprocessing. XGBoost, CatBoost and the neural network need an
early-stopping set, so they are refitted on the inner training set and stop on
the inner validation set, exactly as during the search. Gradient boosting uses
its own internal 10% early-stopping split.

**Evaluation.** The refitted model predicts the validation fold once. The
predicted probabilities are scored and saved.

**Preprocessing.** All preprocessing is fitted on training data only, in this
order:
1. Median imputation.
2. Optionally, univariate feature selection or PCA.
3. Standard scaling, for logistic regression, SVM and the neural network.

**Class weighting.** Weighting is applied by default wherever the algorithm
supports it:

| Algorithms | Weighting |
| --- | --- |
| Logistic regression, random forest, extra trees, SVM | `class_weight="balanced"` |
| XGBoost, LightGBM, CatBoost | `scale_pos_weight` |
| Neural network | `pos_weight` in `BCEWithLogitsLoss` |

SVM probabilities come from Platt scaling.

### Models

| ID | Model | Scaled | Optuna trials | Early stopping |
| --- | --- | --- | --- | --- |
| 0 | Logistic regression (elastic net / L1 / L2, `saga`) | yes | 100 | — |
| 1 | Random forest | no | 150 | — |
| 2 | XGBoost | no | 200 | inner validation set, 50 rounds |
| 3 | Gradient boosting | no | 150 | internal 10% split, 50 iterations |
| 4 | Support vector machine | yes | 80 | — |
| 5 | Neural network (PyTorch MLP) | yes | 100 | inner validation set, 20 epochs |
| 6 | LightGBM | no | 200 | — |
| 7 | CatBoost | no | 150 | inner validation set, 50 rounds |
| 8 | Extra trees | no | 150 | — |

The paper reports seven of these algorithms in detail. Results for XGBoost and
extra trees are available from the authors on request.

### Feature modes

| ID | Mode | Dimensions |
| --- | --- | --- |
| 0 | `nofeat`: all predictors | full |
| 1 | `pca`: principal component analysis | 5, 10, 20, 50 components |
| 2 | `fs_fclassif`: `SelectKBest`, ANOVA F-statistic | k = 5, 10, 20, 50 |
| 3 | `fs_mutual_info`: `SelectKBest`, mutual information | k = 5, 10, 20, 50 |

### Metrics

| Metric | Definition | Reference value |
| --- | --- | --- |
| AUROC | Area under the ROC curve | 0.5 (chance) |
| AUPRC | Area under the precision–recall curve, computed as average precision | Outcome prevalence (no-skill) |
| Brier score | Mean squared error of the predicted probability | prevalence × (1 − prevalence) (no-information) |

Each metric is computed per validation fold and summarised as mean ± SD across
the 10 folds. The effect of feature selection and PCA is the difference in mean
AUROC and AUPRC from the same algorithm trained on all predictors.

<details>
<summary><b>Hyperparameter search spaces</b></summary>

All searches use `TPESampler(seed=42)` and maximise AUROC on the inner
validation set. "log" marks a log-uniform range.

| Model | Search space | Fixed settings |
| --- | --- | --- |
| Logistic regression | `C` 1e-5–1e3 (log); `penalty` ∈ {l1, l2, elasticnet}; `l1_ratio` 0–1 (elastic net only) | `solver="saga"`, `max_iter=3000`, `tol=1e-5` |
| Random forest | `n_estimators` 200–2000 (step 100); `max_depth` 5–30; `min_samples_split` 2–30; `min_samples_leaf` 1–20; `max_features` ∈ {sqrt, log2, 0.5, 0.7, None}; `min_impurity_decrease` 0–0.1; `bootstrap` ∈ {True, False}; `max_samples` 0.5–1.0 (bootstrap only) | — |
| XGBoost | `n_estimators` 200–3000 (step 100); `max_depth` 3–20; `learning_rate` 1e-5–0.5 (log); `subsample`, `colsample_bytree`, `colsample_bylevel` 0.5–1.0; `gamma` 0–10; `min_child_weight` 1–20; `reg_alpha`, `reg_lambda` 1e-5–100 (log); `max_delta_step` 0–10 | `tree_method="hist"`, `eval_metric="logloss"` |
| Gradient boosting | `n_estimators` 200–2000 (step 100); `max_depth` 3–20; `learning_rate` 1e-5–0.5 (log); `subsample` 0.5–1.0; `min_samples_split` 2–30; `min_samples_leaf` 1–20; `max_features` ∈ {sqrt, log2, 0.5, 0.7, None}; `min_impurity_decrease` 0–0.1 | `validation_fraction=0.1`, `n_iter_no_change=50` |
| SVM | `C` 1e-3–1e3 (log); `gamma` ∈ {scale, auto}; `kernel` ∈ {rbf, poly, sigmoid}; `degree` 2–5 (poly); `coef0` 0–10 (poly, sigmoid) | `probability=True` (Platt), `max_iter=5000` |
| Neural network | `n_layers` 2–5; hidden units per layer 32–512 (step 32); `dropout` 0.1–0.6; `lr` 1e-5–1e-2 (log); `batch_size` 16–256 (step 16) | AdamW (weight decay 1e-4); `ReduceLROnPlateau` (factor 0.5, patience 5); ≤ 200 epochs; gradient clipping 1.0 |
| LightGBM | `n_estimators` 200–3000 (step 100); `max_depth` 3–20; `learning_rate` 1e-5–0.5 (log); `num_leaves` 20–300; `subsample` 0.5–1.0; `colsample_bytree` 0.5–1.0; `reg_alpha`, `reg_lambda` 1e-5–100 (log); `min_child_samples` 5–100; `min_child_weight` 1e-5–10 (log) | `subsample_freq=1` |
| CatBoost | `iterations` 200–2000 (step 100); `depth` 3–12; `learning_rate` 1e-5–0.5 (log); `l2_leaf_reg` 1e-3–10 (log); `border_count` 32–255; `bagging_temperature` 0–10; `random_strength` 0–10 | — |
| Extra trees | Same space as random forest | — |

</details>

---

## Installation

```bash
git clone https://github.com/okanbilge/spinal-anesthesia-hypotension.git
cd spinal-anesthesia-hypotension

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires Python 3.9–3.12, because `numpy<2.0` has no wheels for Python 3.13 or
newer. A GPU is optional and is used only by the neural network.

## Data

**The patient dataset is not distributed with this repository.** De-identified
data are available from the corresponding author on reasonable request, subject
to institutional approval. See [data/README.md](data/README.md) for the expected
format.

Place the spreadsheet at `data/dataset.xlsx`, or point the pipeline elsewhere:

```bash
export HYPOTENSION_DATA=/path/to/dataset.xlsx
export HYPOTENSION_OUTPUT=/path/to/experiments
```

Both variables are optional; they default to `data/dataset.xlsx` and
`experiments/` inside the repository. `.gitignore` blocks spreadsheets, model
files and prediction arrays, so patient-level information cannot be committed by
accident.

## Usage

### Run one fold

```bash
# MODEL_ID  SYNDECAN  FOLD_ID  FEATURE_MODE
python hypotension_pipeline.py 6 1 3 0
```

- `MODEL_ID` is 0–8 (see [Models](#models)).
- `SYNDECAN` is `1` to keep syndecan-1 as a predictor and `0` to drop it.
- `FOLD_ID` is 1–10.
- `FEATURE_MODE` is 0–3 (see [Feature modes](#feature-modes)). For modes 1–3,
  all four dimensions (5, 10, 20, 50) run within the same call.

Run the script without arguments for the full CLI reference.

### Run the full grid

The grid has 9 models × 2 predictor sets × 10 folds × 4 feature modes, i.e. 720
independent runs. Run them sequentially, or dispatch one process per
combination, for example as a cluster job array:

```bash
for MODE in 0 1 2 3; do
  for MODEL in 0 1 2 3 4 5 6 7 8; do
    for SYNDECAN in 0 1; do
      for FOLD in $(seq 1 10); do
        python hypotension_pipeline.py $MODEL $SYNDECAN $FOLD $MODE
      done
    done
  done
done
```

Concurrent jobs can share one output directory. The fold-split file is written
atomically, so parallel jobs never read a partially written file.

### Aggregate results

```bash
python hypotension_pipeline.py aggregate
```

This collects every per-fold result into one CSV. It has one row per predictor
set, model, feature mode and dimension, with mean and SD of AUROC, AUPRC and the
Brier score, and ΔAUROC and ΔAUPRC relative to the full-feature model.

## Outputs

```
experiments/
├── fold_splits/
│   └── fold_indices_{with,without}_syndecan.npy   # identical partitions for both predictor sets
├── with_syndecan_1/
│   ├── fold_models/     # fitted estimator + imputer / PCA / selector / scaler, per fold
│   ├── fold_results/    # per-fold AUROC, AUPRC, Brier score and best hyperparameters (JSON)
│   └── predictions/     # per-fold y_true and predicted probabilities (.npy)
├── without_syndecan_1/
│   └── ...
└── summary_metrics_<timestamp>.csv
```

<details>
<summary><b>Summary CSV columns</b></summary>

| Column | Meaning |
| --- | --- |
| `include_syndecan` | `1` with syndecan-1, `0` without |
| `model_name`, `feature_mode`, `feature_mode_label` | Algorithm and feature-reduction scheme |
| `feat_dim`, `dim_label` | Number of components or selected features (`-1` / `full` = all predictors) |
| `n_folds` | Number of folds found (10 when the configuration is complete) |
| `mean_auroc`, `sd_auroc` | AUROC across folds |
| `mean_auprc`, `sd_auprc` | AUPRC (average precision) across folds |
| `mean_brier`, `sd_brier` | Brier score across folds |
| `prevalence` | Outcome prevalence over the validation folds: the no-skill AUPRC. The no-information Brier score is `prevalence × (1 − prevalence)` |
| `delta_auroc`, `delta_auprc` | Mean AUROC / AUPRC minus that of the same model and predictor set with all predictors |

Standard deviations are population SDs across folds (`ddof=0`).

</details>

<details>
<summary><b>Reliability curves from the saved predictions</b></summary>

The out-of-fold probabilities are saved for every fold, so calibration can be
assessed without retraining. For example, the pooled reliability curve of one
configuration:

```python
import glob
import numpy as np
from sklearn.calibration import calibration_curve

files = sorted(glob.glob("experiments/with_syndecan_1/predictions/LightGBM_nofeat_dimfull_fold*_pred.npy"))
preds = [np.load(f, allow_pickle=True).item() for f in files]
y_true = np.concatenate([p["y_true"] for p in preds])
y_prob = np.concatenate([p["y_pred_proba"] for p in preds])

observed, predicted = calibration_curve(y_true, y_prob, n_bins=10)
```

</details>

## Reproducibility

All random seeds are fixed at 42: the fold split, the inner split, the Optuna
sampler, every estimator, PCA, the mutual-information estimator, and the PyTorch
weight initialisation and mini-batch shuffling. Re-running a configuration
reuses the cached fold indices, so results are stable across runs on the same
library versions.

On a GPU, some CUDA kernels are not bit-for-bit deterministic. For exactly
repeatable neural-network results, run on the CPU (`CUDA_VISIBLE_DEVICES=""`).

`requirements.txt` gives the supported version ranges. `xgboost` is capped below
2.0 because the pipeline passes `early_stopping_rounds` to `XGBClassifier.fit()`.
The pipeline was verified end to end with Python 3.11, numpy 1.26.4, pandas
2.3.3, scikit-learn 1.5.2, xgboost 1.7.6, LightGBM 4.7.0, CatBoost 1.2.10,
Optuna 5.1.0 and PyTorch 2.15.0 (CPU).

## Scope

This repository contains the machine-learning pipeline: data preprocessing,
model training, Optuna hyperparameter optimisation, cross-validation and the
performance metrics. The following analyses from the paper are not part of it:

- descriptive statistics and univariate comparisons (IBM SPSS Statistics 26)
- the prespecified Firth-penalised multivariable logistic regression
- the figure scripts

Running the pipeline requires the study dataset (see [Data](#data)).

## Citation

If you use this code, please cite the accompanying publication:

```bibtex
@unpublished{yavuzel2026postspinal,
  title  = {Pre-induction machine learning prediction of post-spinal hypotension in cesarean delivery: Algorithm benchmark and incremental value of serum syndecan-1},
  author = {Yavuzel, Samet and {\"O}zdemir, Okan Bilge and Er {\"O}zta{\c{s}}, Ye{\c{s}}im and {\"O}z, Esin and {\c{C}}a{\u{g}}an, Murat and Ak{\c{c}}a, Ba{\c{s}}ak and K{\i}l{\i}{\c{c}}aslan, Banu},
  note   = {Manuscript submitted for publication},
  year   = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).
