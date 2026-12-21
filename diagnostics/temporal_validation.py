"""Same-center temporal validation. Rows are in order of enrolment. The first 80% (296 patients) develop
the models with the pipeline's tuning (inner 5-fold CV, seed 42). The last 20% (74 patients) are predicted once.

Fixed before the validation set was scored:
  - primary: the mean of the nine models and the five-predictor clinical model
  - all nine models are reported; none is selected
  - the same split tests what the nine procedural variables add (procedural minus main)

Usage: python diagnostics/temporal_validation.py run main|procedural
       python diagnostics/temporal_validation.py summary
       python diagnostics/temporal_validation.py figure     precision-recall and ROC curves, internal and temporal
       python diagnostics/temporal_validation.py reduction MODE K MODEL_ID...   exploratory, see run_external_reduction.sh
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


def run_reduction(feature_mode, feat_dim, model_ids):
    """Exploratory: score one feature mode and k, chosen on internal validation, on the validation set."""
    clf = classifier("main")
    clf.FEATURE_DIMS = [feat_dim]
    for model_id in model_ids:
        clf.run_call(model_id, True, 1, feature_mode)


def validation_predictions(experiment):
    """Validation-set predictions with rows renumbered 1..n, plus the mean of the nine models."""
    clf = classifier(experiment)
    long = clf.collect_predictions()
    nine = long[long.model.isin([c["name"] for c in clf.MODELS_CONFIG.values()]) & (long.feature_mode == 0)]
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


def figure():
    """Precision-recall (left) and ROC (right) curves: internal validation above, temporal validation below."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve
    import paper_analyses as pa

    plt.rcParams["font.family"] = "Arial"
    internal = pa.primary(pd.read_csv(os.path.join(ROOT, "results", "main", "predictions.csv")))
    internal_summary = pa.primary(pd.read_csv(os.path.join(ROOT, "results", "main", "summary.csv"))).set_index("model")
    external = pa.primary(validation_predictions("main"))
    external_summary = pd.read_csv(os.path.join(hp.RESULTS_ROOT, "temporal_summary.csv"))
    external_summary = external_summary[external_summary.experiment == "main"].set_index("model")
    rows = [("Internal validation", internal, internal_summary, "370 patients, pooled over 5 outer folds"),
            ("Temporal validation", external, external_summary, "last 74 patients, models built on the first 296")]

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 7.0))
    for row, (name, preds, summ, note) in enumerate(rows):
        pr_ax, roc_ax = axes[row]
        for model, (label, color) in pa.FIGURE_MODELS.items():
            g = preds[preds.model == model]
            s = summ.loc[model]
            precision, recall, _ = precision_recall_curve(g.y_true, g.y_pred)
            pr_ax.step(recall, precision, where="post", color=color, linewidth=2,
                       label=f"{label}\nAUPRC {s.auprc:.2f} ({s.auprc_ci_low:.2f}-{s.auprc_ci_high:.2f})")
            fpr, tpr, _ = roc_curve(g.y_true, g.y_pred)
            roc_ax.plot(fpr, tpr, color=color, linewidth=2,
                        label=f"{label}\nAUROC {s.auroc:.2f} ({s.auroc_ci_low:.2f}-{s.auroc_ci_high:.2f})")
        prevalence = preds[preds.model == "ClinicalLR"].y_true.mean()
        pr_ax.axhline(prevalence, color=pa.GRAY, linewidth=1, linestyle="--")
        pr_ax.text(0.02, prevalence - 0.015, f"Event rate {prevalence:.2f}", fontsize=7, color="#666666", va="top")
        roc_ax.plot([0, 1], [0, 1], color=pa.GRAY, linewidth=1, linestyle="--")
        pr_ax.set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", xlim=(0, 1), ylim=(0, 1.02))
        roc_ax.set(xlabel="1 - specificity", ylabel="Sensitivity", xlim=(0, 1), ylim=(0, 1.02))
        pr_ax.set_title(f"{name}: precision-recall\n{note}", loc="left", fontsize=9, color=pa.INK)
        roc_ax.set_title(f"{name}: ROC", loc="left", fontsize=9, color=pa.INK)
        pr_ax.legend(fontsize=6.5, frameon=False, loc="lower left")
        roc_ax.legend(fontsize=6.5, frameon=False, loc="lower right")
        for ax in (pr_ax, roc_ax):
            pa._style(ax)
            ax.xaxis.label.set_fontsize(9)
            ax.yaxis.label.set_fontsize(9)
    fig.text(0.01, -0.01, "95% bootstrap CIs in brackets; predictors include syndecan-1.", fontsize=7, color="#666666")
    fig.tight_layout()
    pa._save(fig, "figure_internal_external")
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary()
    elif sys.argv[1] == "figure":
        figure()
    elif sys.argv[1] == "reduction":
        run_reduction(int(sys.argv[2]), int(sys.argv[3]), [int(m) for m in sys.argv[4:]])
    else:
        run(sys.argv[2])
