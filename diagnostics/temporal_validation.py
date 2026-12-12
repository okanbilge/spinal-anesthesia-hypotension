"""Temporal validation. Rows are in order of enrolment: the first 80% develop the models
with the pipeline's tuning (inner 5-fold CV, seed 42) and the last 20% are predicted once.

Specified before the validation set was scored:
  - primary: the mean of the nine models and the five-predictor clinical model
  - every one of the nine models is reported; none is selected
  - the same split answers what the nine procedural variables add (procedural minus main)

Usage: python diagnostics/temporal_validation.py run main|procedural
       python diagnostics/temporal_validation.py summary
Results in results/temporal/.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import hypotension_pipeline as hp  # noqa: E402
from paper_analyses import CLINICAL_PREDICTORS  # noqa: E402

hp.RESULTS_ROOT = os.path.join(ROOT, "results", "temporal")
DEVELOPMENT_FRACTION = 0.8


def classifier(experiment):
    clf = hp.HypotensionClassifier(experiment)
    clf.n_folds = 1

    def temporal_split(y):
        n_dev = int(round(len(y) * DEVELOPMENT_FRACTION))
        dev, val = np.arange(n_dev), np.arange(n_dev, len(y))
        table = pd.DataFrame({"row": np.arange(1, len(y) + 1), "fold": (np.arange(len(y)) >= n_dev).astype(int)})
        os.makedirs(clf.base_path, exist_ok=True)
        table.to_csv(os.path.join(clf.base_path, "folds.csv"), index=False)
        return {1: (dev, val)}

    clf.make_folds = temporal_split
    return clf


def run(experiment):
    clf = classifier(experiment)
    for model_id in clf.MODELS_CONFIG:
        clf.run_call(model_id, True, 1, 0)
    if experiment == "main":
        X, y, folds = clf.load_data()
        dev, val = folds[1]
        model = make_pipeline(clf.get_imputer(), StandardScaler(), LogisticRegression(penalty=None, max_iter=5000))
        model.fit(X.iloc[dev][CLINICAL_PREDICTORS].values, y.iloc[dev].values)
        proba = model.predict_proba(X.iloc[val][CLINICAL_PREDICTORS].values)[:, 1]
        clf.save_predictions({"proba": proba}, y.iloc[val].values, val, "ClinicalLR", 1, True, 0, None)


def validation_predictions(experiment):
    """Validation-set predictions with rows renumbered 1..n, plus the mean of the nine models."""
    clf = classifier(experiment)
    long = clf.collect_predictions()
    nine = long[long.model.isin([c["name"] for c in clf.MODELS_CONFIG.values()])]
    if nine.model.nunique() == len(clf.MODELS_CONFIG):
        mean = nine.groupby(["row", "fold", "syndecan", "feature_mode", "feat_dim", "y_true"], as_index=False).y_pred.mean()
        long = pd.concat([long, mean.assign(model="MeanEnsemble")], ignore_index=True)
    long["row"] = long["row"] - long["row"].min() + 1
    return long


def summary():
    main, proc = validation_predictions("main"), validation_predictions("procedural")
    n = main.row.nunique()
    out = os.path.join(hp.RESULTS_ROOT, "temporal_summary.csv")
    pd.concat([hp.summarise(main, n).assign(experiment="main"),
               hp.summarise(proc, n).assign(experiment="procedural")]).to_csv(out, index=False)
    keys = hp.CONFIG_KEYS
    hp.paired_delta(main, proc, keys, n, "main", "procedural").to_csv(
        os.path.join(hp.RESULTS_ROOT, "temporal_procedural_vs_main.csv"), index=False)
    ref = main[main.model == "ClinicalLR"].drop(columns="model")
    rows = []
    for model in sorted(set(main.model) - {"ClinicalLR"}):
        d = hp.paired_delta(ref, main[main.model == model].drop(columns="model"),
                            ["syndecan", "feature_mode", "feat_dim"], n, "clinical", model)
        rows.append(d.rename(columns={f"auroc_{model}": "auroc_model", f"auprc_{model}": "auprc_model"}).assign(model=model))
    pd.concat(rows).to_csv(os.path.join(hp.RESULTS_ROOT, "temporal_ml_vs_clinical.csv"), index=False)
    print(f"Saved temporal results in {hp.RESULTS_ROOT}")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    else:
        run(sys.argv[2])
