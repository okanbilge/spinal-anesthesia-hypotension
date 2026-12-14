# Spinal Anesthesia Hypotension

Code for the machine-learning analysis in:

> Yavuzel S, Özdemir OB, Er Öztaş Y, Öz E, Çağan M, Akça B, Kılıçaslan B.
> *Pre-induction machine learning prediction of post-spinal hypotension in
> cesarean delivery: Algorithm benchmark and incremental value of serum
> syndecan-1.* Manuscript submitted for publication.

We predict hypotension within 15 minutes of spinal anesthesia for elective
cesarean delivery in 370 parturients (210 events, 56.8%; ClinicalTrials.gov
[NCT06158542](https://clinicaltrials.gov/study/NCT06158542)). The predictors are
114 variables known before spinal injection. Nine classifiers are compared,
with and without serum syndecan-1.

## Method

1. **Nested cross-validation.** One stratified 5-fold outer split of the
   outcome (seed 42) is shared by every model, predictor set and data file.
   Within each outer training fold, Optuna (TPE, 100 trials) tunes the
   hyperparameters by stratified 5-fold inner cross-validation, scored by
   mean AUROC. Median imputation, scaling and feature reduction are fitted on
   inner training data only.
2. **Refit and evaluation.** The best configuration is refitted on the whole
   outer training fold (XGBoost, LightGBM, CatBoost and the neural network use the mean
   inner early-stopping point) and applied once to the held-out fold.
3. **No class weighting or resampling** (the event rate is 56.8%).
4. **Metrics** on the pooled out-of-fold predictions of all 370 patients:
   AUROC and AUPRC with bootstrap 95% CIs (2000 resamples of patients),
   Brier score with its 95% CI and no-information value, calibration slope
   and intercept, a calibration table by tenths of predicted risk, and a
   decision curve (net benefit). Fold mean ± SD of AUROC is secondary.
   Paired comparisons (with vs. without syndecan-1; procedural vs. main data)
   give the AUROC and AUPRC differences with paired bootstrap 95% CIs.
5. **Reproducibility.** Every random element (folds, Optuna, models, outcome
   permutation, bootstrap) uses seed 42. Runs are on CPU; LightGBM runs in
   deterministic mode. Each experiment records the data checksum, code
   commit, package versions and hardware in `run_manifest.json`.

Models: 0 logistic regression, 1 random forest, 2 XGBoost, 3 gradient boosting,
4 SVM, 5 neural network (MLP), 6 LightGBM, 7 CatBoost, 8 extra trees.

Feature modes: 0 all predictors (**primary analysis**); 1 PCA; 2 SelectKBest,
ANOVA F-test; 3 SelectKBest, mutual information. Modes 1–3 are secondary
analyses, each run with k = 5, 10, 20 and 50, and all are reported.

PCA is fitted on standardised predictors. The first run applied PCA before
standardisation, so components were dominated by predictors on large scales;
mode 1 was rerun after the fix with `bash diagnostics/run_pca.sh python`.

### Experiments

| Experiment | Data | Predictors | Syndecan-1 | Feature modes | Purpose |
| --- | --- | --- | --- | --- | --- |
| `main` | `okan_dataset_ana_v2.xlsx` | 114 | with and without | 0–3 | primary analysis |
| `procedural` | `okan_dataset_islemsel_v2.xlsx` | 114 + 9 procedural | with | 0 | sensitivity: variables set during the spinal procedure (bupivacaine and fentanyl volume and dose, number of punctures, needle type and gauge, operator experience, puncture level) |
| `negative_control` | `okan_dataset_ana_v2.xlsx`, outcome permuted (seed 42) | 114 | with | 0 | negative control: AUROC should be near 0.50 |

The two data files have the same rows, row order and outcome, so `main` and
`procedural` use the same outer folds and their predictions can be compared
patient by patient. The negative control stratifies its folds on the permuted
outcome, as the real analysis does on the real one.

### Changes from the earlier analysis

- All nine models and all feature modes are reported; mode 0 is primary.
  Previously the best of nine models and 13 feature configurations was reported.
- Hypotension at a previous spinal anesthetic enters as two indicators
  (`psh_var`, `psh_bilinmiyor`) instead of one 0/1/2 column.
- The nine procedural variables were removed from the main predictor set and
  are examined only in the sensitivity analysis.
- Class weighting was removed.
- Search spaces were narrowed to the sample size (shallow trees, learning
  rates 0.01–0.3, early stopping for all boosting models) and every
  algorithm gets the same 100 trials.
- Pooled AUROC and AUPRC with confidence intervals, calibration, decision
  curves and a negative control were added to the fold mean ± SD.

<details>
<summary>Hyperparameter search spaces</summary>

The spaces are sized for about 240 patients per inner training set. Every
algorithm gets 100 Optuna trials. XGBoost, LightGBM and CatBoost run up to 1000
boosting rounds with early stopping (50 rounds) on the inner validation fold;
the neural network trains up to 200 epochs with early stopping (20 epochs).

| Model | Search space | Fixed |
| --- | --- | --- |
| Logistic regression | `C` 1e-4–1e2 (log); penalty l1 / l2 / elasticnet; `l1_ratio` 0–1 | saga solver |
| Random forest | `max_depth` 2–16; `min_samples_leaf` 1–20; `max_features` sqrt / log2 / 0.3 / 0.5; `max_samples` 0.5–1 | 500 trees, bootstrap |
| Extra trees | `max_depth` 2–16; `min_samples_leaf` 1–20; `max_features` sqrt / log2 / 0.3 / 0.5 | 500 trees, no bootstrap |
| XGBoost | `max_depth` 2–6; `learning_rate` 0.01–0.3 (log); `subsample` 0.5–1; `colsample_bytree` 0.3–1; `min_child_weight` 1–10; `gamma` 0–5; `reg_alpha`, `reg_lambda` 1e-3–10 (log) | hist; early stopping |
| Gradient boosting | `n_estimators` 50–1000; `learning_rate` 0.01–0.3 (log); `max_depth` 2–6; `subsample` 0.5–1; `min_samples_leaf` 1–20; `max_features` sqrt / 0.3 / 0.5 / all | |
| SVM | kernel rbf / linear; `C` 1e-3–1e2 (log); `gamma` 1e-4–1 (log, rbf) | Platt scaling |
| Neural network | 1–3 layers of 16–128 units; dropout 0.1–0.5; learning rate 1e-4–1e-2 (log); batch size 16–64; weight decay 1e-5–1e-2 (log) | AdamW, batch norm |
| LightGBM | `learning_rate` 0.01–0.3 (log); `num_leaves` 4–32; `max_depth` 2–6; `min_child_samples` 5–40; `subsample` 0.5–1; `colsample_bytree` 0.3–1; `reg_alpha`, `reg_lambda` 1e-3–10 (log) | early stopping; deterministic |
| CatBoost | `depth` 2–8; `learning_rate` 0.01–0.3 (log); `l2_leaf_reg` 1–10 (log); `random_strength` 0–5; `bagging_temperature` 0–1 | early stopping |

</details>

## Usage

```bash
conda create -n hypo-v2 python=3.11
conda activate hypo-v2
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The patient data are not included; they are available from the corresponding
author on reasonable request. [data/README.md](data/README.md) describes the
expected files.

```bash
# Run an experiment. Finished parts are skipped, so an interrupted run
# can simply be restarted. Mode 0 (primary) runs first.
python hypotension_pipeline.py run main
python hypotension_pipeline.py run procedural
python hypotension_pipeline.py run negative_control

# Optional: split a run across terminals or machines.
python hypotension_pipeline.py run main --models 0 1 2 --modes 0

# Pooled metrics per experiment
python hypotension_pipeline.py aggregate main

# What the 9 procedural variables add (paired, same patients and folds)
python hypotension_pipeline.py compare main procedural
```

Outputs in `results/<experiment>/`:

| File | Content |
| --- | --- |
| `run_manifest.json` | data checksum, seeds, code commit, package versions, hardware |
| `folds.csv` | outer fold of every patient (`row` = row number in the data file) |
| `predictions.csv` | every out-of-fold prediction |
| `summary.csv` | one row per model, predictor set, feature mode and k |
| `calibration_curve.csv` | observed vs. predicted risk by tenths of predicted risk |
| `net_benefit.csv` | decision curve, thresholds 0.05–0.95 |
| `syndecan_delta.csv` | paired AUROC and AUPRC differences, with minus without syndecan-1 |
| `*/fold_results/`, `*/fold_models/`, `*/predictions/` | per-fold metrics, best hyperparameters, run time, fitted models and probabilities |

`compare` writes `results/compare_<B>_vs_<A>.csv`.

### Exploratory analyses

Run after the primary results were seen and reported as exploratory:

- `diagnostics/tuning_ablation.py`: traces the AUROC of 0.69 reported by the first
  pipeline, which tuned hyperparameters on the outer fold it reported.
- `main_derived` and `procedural_derived`: the main and procedural experiments with
  BMI, shock index, mean arterial and pulse pressure, comorbidity and medication counts
  (and bupivacaine dose per height), without binary columns positive in fewer than five patients.
- `diagnostics/extra_models.py`: FLAML AutoML (inner 5-fold CV, 200 iterations) and the
  mean probability of the nine models, saved alongside the pipeline's predictions.

```bash
bash diagnostics/run_exploratory.sh python
```

### Manuscript analyses

`paper_analyses.py` writes to `results/paper/`:

| Step | Output |
| --- | --- |
| `clinical` | five-predictor logistic model (`psh_var`, `psh_bilinmiyor`, age, baseline systolic pressure and heart rate) on the same outer folds; `ml_vs_clinical.csv` |
| `importance` | permutation importance (held-out AUROC) of the fitted mode-0 models |
| `permutation` | permutation test, 200 permuted outcomes, penalized logistic model |
| `seeds` | pooled AUROC of the fast models over 20 fold seeds |
| `sample_size` | minimum sample size by Riley et al. (BMJ 2020) |
| `figures` | procedural difference, ROC/calibration/decision curves, importance, permutation null |

`diagnostics/seed_check.py SEED` reruns the primary analysis with another seed.
`diagnostics/temporal_validation.py` develops the models on the first 80% of patients (enrolment order)
and predicts the last 20% once (`bash diagnostics/run_temporal.sh python`).
`diagnostics/method_figures.py` draws bootstrap rainclouds of AUROC and AUPRC by method set (all predictors,
feature selection, PCA) and the best entry of each set; the best entries are chosen on the same patients
they are scored on and are exploratory.
`bash diagnostics/run_paper.sh python` runs all of these.

The descriptive statistics and the Firth regression are not part of this repository.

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
