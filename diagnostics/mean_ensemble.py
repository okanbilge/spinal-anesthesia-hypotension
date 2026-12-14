"""Mean predicted probability of the nine pipeline models, saved in the pipeline's format.
Nothing is fitted. `aggregate` and `compare` then include it as MeanEnsemble.

Usage: python diagnostics/mean_ensemble.py EXPERIMENT
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import hypotension_pipeline as hp  # noqa: E402


def run(experiment):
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
        clf.save_predictions({"proba": wide.mean(axis=1).values}, y_true, wide.index.values - 1, "MeanEnsemble",
                             fold, bool(syndecan), mode, None if dim == -1 else dim)


if __name__ == "__main__":
    run(sys.argv[1])
