"""Exploratory models on the pipeline's outer folds; predictions are saved in the pipeline's format,
so `aggregate` and `compare` include them.

  flaml EXPERIMENT     FLAML AutoML tuned by inner 5-fold CV, syndecan-1 set, all predictors
  ensemble EXPERIMENT  mean predicted probability of the nine pipeline models (nothing is fitted)
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import hypotension_pipeline as hp  # noqa: E402

FLAML_ITERATIONS = 200
FLAML_ESTIMATORS = ["lgbm", "rf", "xgboost", "extra_tree", "xgb_limitdepth", "lrl1"]


def save(clf, proba, y_true, val_idx, name, fold, syndecan, mode, dim):
    clf.save_predictions({"proba": proba}, y_true, val_idx, name, fold, syndecan, mode, dim)


def run_flaml(experiment):
    from flaml import AutoML

    clf = hp.HypotensionClassifier(experiment)
    X, y, folds = clf.load_data()
    for fold in range(1, clf.n_folds + 1):
        out = os.path.join(clf.with_syndecan_path, "predictions", f"FLAML_nofeat_dimfull_fold{fold}_pred.npy")
        if os.path.exists(out):
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tr, te = folds[fold]
        imputer = clf.get_imputer().fit(X.iloc[tr].values)
        automl = AutoML()
        automl.fit(
            imputer.transform(X.iloc[tr].values), y.iloc[tr].values,
            task="classification", metric="roc_auc", eval_method="cv", n_splits=5,
            split_type="stratified", estimator_list=FLAML_ESTIMATORS,
            time_budget=-1, max_iter=FLAML_ITERATIONS, seed=hp.RANDOM_STATE, n_jobs=4, verbose=0,
        )
        proba = automl.predict_proba(imputer.transform(X.iloc[te].values))[:, 1]
        save(clf, proba, y.iloc[te].values, te, "FLAML", fold, True, 0, None)
        print(f"{experiment} FLAML fold {fold}: {automl.best_estimator}, AUROC {hp.auroc(y.iloc[te].values, proba):.3f}", flush=True)


def run_ensemble(experiment):
    clf = hp.HypotensionClassifier(experiment)
    long = clf.collect_predictions()
    long = long[long.model.isin(clf.ESTIMATORS) | (long.model == "NeuralNetwork")]
    n_models = len(clf.MODELS_CONFIG)
    for (syndecan, mode, dim, fold), g in long.groupby(["syndecan", "feature_mode", "feat_dim", "fold"]):
        wide = g.pivot(index="row", columns="model", values="y_pred")
        if wide.shape[1] != n_models or wide.isna().any().any():
            print(f"Skipped, not all {n_models} models finished: syndecan {syndecan}, mode {mode}, k {dim}, fold {fold}")
            continue
        y_true = g.drop_duplicates("row").set_index("row").loc[wide.index, "y_true"].values
        save(clf, wide.mean(axis=1).values, y_true, wide.index.values - 1, "MeanEnsemble",
             fold, bool(syndecan), mode, None if dim == -1 else dim)


if __name__ == "__main__":
    {"flaml": run_flaml, "ensemble": run_ensemble}[sys.argv[1]](sys.argv[2])
