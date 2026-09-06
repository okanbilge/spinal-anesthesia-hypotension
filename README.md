# Spinal Anesthesia Hypotension

Machine learning pipeline for predicting hypotension following spinal
anesthesia, and the reference implementation for the accompanying publication.

Nine classifiers are evaluated under four feature-reduction schemes on a fixed
10-fold stratified cross-validation split, for two predictor sets: **with** and
**without** syndecan-1. Every fold is an independent process, which makes the
full grid trivially parallel on a cluster.

---

## Design

**Fixed fold splits.** The 10-fold stratified split is generated once and cached
in `fold_splits/fold_indices_{with,without}_syndecan.npy`. Every model, feature
mode and dimension therefore sees exactly the same patients in train and
validation, so comparisons between them are paired.

**Leak-free preprocessing.** Median imputation, PCA / feature selection and
scaling are all fitted on the training fold only and applied to the validation
fold.

**Class imbalance.** Handled per model family: `class_weight="balanced"` for the
scikit-learn models and SVM, `scale_pos_weight` for the boosted trees, and a
`pos_weight`ed `BCEWithLogitsLoss` for the neural network.

**Hyperparameter search.** Optuna TPE with a fixed seed, 80-200 trials per model
depending on family. The best configuration is refit and its validation
predictions are written to disk as `.npy`, which is what the ensemble analysis
later consumes.

### Models

| ID | Model | Scaled |
| --- | --- | --- |
| 0 | Logistic Regression | yes |
| 1 | Random Forest | no |
| 2 | XGBoost | no |
| 3 | Gradient Boosting | no |
| 4 | SVM | yes |
| 5 | Neural Network (PyTorch MLP) | yes |
| 6 | LightGBM | no |
| 7 | CatBoost | no |
| 8 | Extra Trees | no |

### Feature modes

| ID | Mode | Dimensions |
| --- | --- | --- |
| 0 | `nofeat` — all predictors | full |
| 1 | `pca` | 5, 10, 20, 50 |
| 2 | `fs_fclassif` — SelectKBest, ANOVA F | 5, 10, 20, 50 |
| 3 | `fs_mutual_info` — SelectKBest, mutual information | 5, 10, 20, 50 |

---

## Installation

```bash
git clone https://github.com/okanbilge/spinal-anesthesia-hypotension.git
cd spinal-anesthesia-hypotension

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.9 or newer. A GPU is optional and is used only by the neural network.

## Data

**The patient dataset is private and is not distributed with this repository.**
See [data/README.md](data/README.md) for the expected format. Place your
spreadsheet at `data/dataset.xlsx`, or point the pipeline elsewhere:

```bash
export HYPOTENSION_DATA=/path/to/dataset.xlsx
export HYPOTENSION_OUTPUT=/path/to/experiments
```

Both variables are optional; they default to `data/dataset.xlsx` and
`experiments/` inside the repository. `.gitignore` blocks spreadsheets, model
files and prediction arrays so that no patient-level information can be
committed by accident.

## Usage

### Run one fold

```bash
# MODEL_ID  SYNDECAN  FOLD_ID  FEATURE_MODE
python hypotension_pipeline.py 2 1 3 0
```

`SYNDECAN` is `1` to keep syndecan-1 as a predictor and `0` to drop it.
`FOLD_ID` is 1-10. For a feature mode other than `0`, all four dimensions
(5, 10, 20, 50) are run within the same call.

### Run the full grid

The four arguments are independent, so the whole grid (9 models x 2 arms x
10 folds x 4 feature modes) can be run sequentially or dispatched one process
per combination on a cluster:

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

The CLI takes exactly one combination per call precisely so that it maps onto a
job-array index without further changes.

### Ensemble analysis

Averages the saved per-fold probabilities across models, and reports both the
all-model and top-3 voting ensembles.

```bash
# SYNDECAN  FEATURE_MODE  [FEAT_DIM]
python hypotension_pipeline.py ensemble 1 0
python hypotension_pipeline.py ensemble 0 2 20
```

### Aggregate results

Collects every per-fold JSON into one summary CSV with mean and standard
deviation of AUC, accuracy, precision, recall and F1 per configuration.

```bash
python hypotension_pipeline.py aggregate
```

Run without arguments for the full CLI reference.

## Output layout

```
experiments/
├── fold_splits/
│   └── fold_indices_{with,without}_syndecan.npy
├── with_syndecan_1/
│   ├── fold_models/     # fitted estimator + imputer/scaler/PCA/selector per fold
│   ├── fold_results/    # per-fold metrics as JSON, including the ROC curve
│   └── predictions/     # y_true and y_pred_proba per fold, for the ensembles
├── without_syndecan_1/
│   └── ...
└── summary_metrics_<timestamp>.csv
```

## Reproducibility

All random seeds are fixed at 42: the fold split, the Optuna sampler and every
estimator. Re-running a completed configuration reuses the cached fold indices,
so results are stable across runs and across machines with the same library
versions. `requirements.txt` pins the ranges the study was run with; note in
particular that xgboost is capped below 2.0, since the pipeline passes
`early_stopping_rounds` to `XGBClassifier.fit()`.

## Citation

If you use this code, please cite the accompanying publication.

```bibtex
@article{ozdemir_hypotension,
  title   = {},
  author  = {},
  journal = {},
  year    = {},
  doi     = {}
}
```

## License

MIT, see [LICENSE](LICENSE).
