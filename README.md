# Spinal Anesthesia Hypotension

Code for the machine-learning analysis in:

> Yavuzel S, Özdemir OB, Er Öztaş Y, Öz E, Çağan M, Akça B, Kılıçaslan B.
> *Pre-induction machine learning prediction of post-spinal hypotension in
> cesarean delivery: Algorithm benchmark and incremental value of serum
> syndecan-1.* Manuscript submitted for publication.

We predict hypotension within 15 minutes of spinal anesthesia for elective
cesarean delivery. The predictors are 122 variables available before the block,
from 370 parturients (ClinicalTrials.gov
[NCT06158542](https://clinicaltrials.gov/study/NCT06158542)). Nine classifiers
are compared, with and without serum syndecan-1.

## Method

1. One stratified 10-fold split is created and reused by every experiment.
2. Within each training fold, Optuna (TPE, 80–200 trials) tunes the
   hyperparameters by stratified 5-fold cross-validation, scored by mean AUROC.
   All preprocessing is fitted inside the inner folds.
3. The best configuration is refitted on the whole training fold. XGBoost,
   CatBoost and the neural network early-stop during tuning; in the refit they
   use the mean stopping point.
4. The held-out fold is predicted once and scored by AUROC, AUPRC (average
   precision) and the Brier score.

Models: 0 logistic regression, 1 random forest, 2 XGBoost, 3 gradient boosting,
4 SVM, 5 neural network (MLP), 6 LightGBM, 7 CatBoost, 8 extra trees.

Feature modes:
- 0: all predictors
- 1: PCA
- 2: SelectKBest with the ANOVA F-test
- 3: SelectKBest with mutual information

Modes 1–3 are run with k = 5, 10, 20 and 50.

Class weighting is used where the algorithm supports it, and all seeds are 42.

<details>
<summary>Hyperparameter search spaces</summary>

| Model | Search space |
| --- | --- |
| Logistic regression | `C` 1e-5–1e3 (log); penalty l1 / l2 / elasticnet; `l1_ratio` 0–1 |
| Random forest, extra trees | `n_estimators` 200–2000; `max_depth` 5–30; `min_samples_split` 2–30; `min_samples_leaf` 1–20; `max_features` sqrt / log2 / 0.5 / 0.7 / all; `min_impurity_decrease` 0–0.1; `bootstrap`; `max_samples` 0.5–1 |
| XGBoost | `n_estimators` ≤ 3000; `max_depth` 3–20; `learning_rate` 1e-5–0.5 (log); `subsample`, `colsample_bytree`, `colsample_bylevel` 0.5–1; `gamma` 0–10; `min_child_weight` 1–20; `reg_alpha`, `reg_lambda` 1e-5–100 (log); `max_delta_step` 0–10 |
| Gradient boosting | `n_estimators` 200–2000; `max_depth` 3–20; `learning_rate` 1e-5–0.5 (log); `subsample` 0.5–1; `min_samples_split` 2–30; `min_samples_leaf` 1–20; `max_features` as above; `min_impurity_decrease` 0–0.1 |
| SVM | `C` 1e-3–1e3 (log); `gamma` scale / auto; kernel rbf / poly / sigmoid; `degree` 2–5; `coef0` 0–10 |
| Neural network | 2–5 layers of 32–512 units; dropout 0.1–0.6; learning rate 1e-5–1e-2 (log); batch size 16–256 |
| LightGBM | `n_estimators` 200–3000; `max_depth` 3–20; `learning_rate` 1e-5–0.5 (log); `num_leaves` 20–300; `subsample`, `colsample_bytree` 0.5–1; `reg_alpha`, `reg_lambda` 1e-5–100 (log); `min_child_samples` 5–100; `min_child_weight` 1e-5–10 (log) |
| CatBoost | `iterations` ≤ 2000; `depth` 3–12; `learning_rate` 1e-5–0.5 (log); `l2_leaf_reg` 1e-3–10 (log); `border_count` 32–255; `bagging_temperature`, `random_strength` 0–10 |

</details>

## Usage

```bash
pip install -r requirements.txt      # Python 3.9–3.12
```

The patient data are not included; they are available from the corresponding
author on reasonable request. [data/README.md](data/README.md) describes the
expected format.

The pipeline reads `data/dataset.xlsx` and writes to `experiments/`. To use
other paths, set `HYPOTENSION_DATA` and `HYPOTENSION_OUTPUT`.

Each call runs one model, predictor set, fold and feature mode. The full design
is 9 × 2 × 10 × 4 = 720 independent runs, so it is easy to split across a
cluster.

```bash
# python hypotension_pipeline.py MODEL_ID SYNDECAN(0/1) FOLD(1-10) FEATURE_MODE
python hypotension_pipeline.py 6 1 3 0

python hypotension_pipeline.py aggregate
```

`aggregate` writes `summary_metrics_<timestamp>.csv`, with one row per
configuration. Each row gives:
- mean ± SD across folds of AUROC, AUPRC and the Brier score
- the outcome prevalence
- the change in AUROC and AUPRC relative to the same model with all predictors

For each fold, `experiments/` also contains:
- the fitted model
- the metrics and best hyperparameters
- the predicted probabilities, which you can use for calibration plots

Runs are reproducible on a CPU. We tested the code with Python 3.11,
scikit-learn 1.5.2, xgboost 1.7.6, LightGBM 4.7.0, CatBoost 1.2.10, Optuna 5.1.0
and PyTorch 2.15.

The descriptive statistics, the Firth regression and the figures are not part
of this repository.

## Citation

```bibtex
@unpublished{yavuzel2026postspinal,
  title  = {Pre-induction machine learning prediction of post-spinal hypotension in cesarean delivery: Algorithm benchmark and incremental value of serum syndecan-1},
  author = {Yavuzel, Samet and {\"O}zdemir, Okan Bilge and Er {\"O}zta{\c{s}}, Ye{\c{s}}im and {\"O}z, Esin and {\c{C}}a{\u{g}}an, Murat and Ak{\c{c}}a, Ba{\c{s}}ak and K{\i}l{\i}{\c{c}}aslan, Banu},
  note   = {Manuscript submitted for publication},
  year   = {2026}
}
```

MIT License, see [LICENSE](LICENSE).
