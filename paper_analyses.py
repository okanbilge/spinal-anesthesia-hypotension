"""Analyses and figures for the manuscript, built on the pipeline's results.

  python paper_analyses.py clinical      five-predictor logistic model on the outer folds, compared with the ML models
  python paper_analyses.py importance    permutation importance of the fitted mode-0 models
  python paper_analyses.py permutation   permutation test with a fast penalized logistic model
  python paper_analyses.py seeds         pooled AUROC of the fast models over 20 fold seeds
  python paper_analyses.py sample_size   Riley et al. minimum sample size
  python paper_analyses.py figures       manuscript figures
  python paper_analyses.py all

Outputs go to results/paper/. Run `aggregate main` after `clinical` so that summary.csv includes the clinical model.
"""

import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import hypotension_pipeline as hp

OUT = os.path.join(hp.RESULTS_ROOT, "paper")
CLINICAL_PREDICTORS = ["psh_var", "psh_bilinmiyor", "yas", "giris_sistolik", "giris_nabiz"]
N_PERMUTATIONS = 200
N_IMPORTANCE_REPEATS = 20
N_SEEDS = 20
PRIMARY = dict(syndecan=1, feature_mode=0, feat_dim=-1)


def primary_free(df, models):
    """Syndecan-1 rows of the reduction modes, which primary() leaves out."""
    return df[(df.syndecan == 1) & df.feature_mode.isin(list(REDUCTION_MODES)) & df.model.isin(models)]


def primary(df):
    return df[(df.syndecan == 1) & (df.feature_mode == 0) & (df.feat_dim == -1)]


def save_csv(table, name):
    os.makedirs(OUT, exist_ok=True)
    table.to_csv(os.path.join(OUT, name), index=False)
    print(f"Saved {os.path.join(OUT, name)}")


# ==================== CLINICAL REFERENCE MODEL ====================
def clinical():
    """Unpenalized logistic regression on five clinical predictors, same outer folds as the pipeline."""
    clf = hp.HypotensionClassifier("main")
    X, y, folds = clf.load_data()
    for fold in range(1, clf.n_folds + 1):
        tr, te = folds[fold]
        model = make_pipeline(clf.get_imputer(), StandardScaler(), LogisticRegression(penalty=None, max_iter=5000))
        model.fit(X.iloc[tr][CLINICAL_PREDICTORS].values, y.iloc[tr].values)
        proba = model.predict_proba(X.iloc[te][CLINICAL_PREDICTORS].values)[:, 1]
        clf.save_predictions({"proba": proba}, y.iloc[te].values, te, "ClinicalLR", fold, True, 0, None)

    long = primary(clf.collect_predictions())
    n = len(clf.read_folds())
    ref = long[long.model == "ClinicalLR"].drop(columns="model")
    rows = []
    for model in sorted(set(long.model) - {"ClinicalLR"}):
        d = hp.paired_delta(ref, long[long.model == model].drop(columns="model"),
                            ["syndecan", "feature_mode", "feat_dim"], n, "clinical", model)
        rows.append(d.rename(columns={f"auroc_{model}": "auroc_model", f"auprc_{model}": "auprc_model"}).assign(model=model))
    save_csv(pd.concat(rows, ignore_index=True), "ml_vs_clinical.csv")


# ==================== PERMUTATION IMPORTANCE ====================
def importance():
    """Drop in held-out AUROC when one predictor is permuted, averaged over the five outer folds."""
    clf = hp.HypotensionClassifier("main")
    X, y, folds = clf.load_data()
    rows = []
    for f in sorted(glob.glob(os.path.join(clf.with_syndecan_path, "fold_models", "*_nofeat_dimfull_fold*_model.pkl"))):
        model_name = os.path.basename(f).split("_")[3]
        if model_name == "NeuralNetwork":
            continue
        with open(f, "rb") as fh:
            m = pickle.load(fh)
        te = folds[m["fold"]][1]
        X_te = hp.HypotensionClassifier.apply_preprocessing(X.iloc[te].values, m["imputer"], m["scaler"], None, None)
        hp.HypotensionClassifier._single_thread_predict(m["model"])
        r = permutation_importance(m["model"], X_te, y.iloc[te].values, scoring="roc_auc",
                                   n_repeats=N_IMPORTANCE_REPEATS, random_state=hp.RANDOM_STATE, n_jobs=1)
        rows.append(pd.DataFrame({"model": model_name, "fold": m["fold"], "feature": X.columns,
                                  "importance": r.importances_mean}))
        print(f"importance: {model_name} fold {m['fold']}", flush=True)

    per_fold = pd.concat(rows, ignore_index=True)
    per_model = per_fold.groupby(["model", "feature"], as_index=False).importance.mean()
    per_model["rank"] = per_model.groupby("model").importance.rank(ascending=False)
    overall = (per_model.groupby("feature")
               .agg(mean_importance=("importance", "mean"), mean_rank=("rank", "mean"),
                    n_models_top10=("rank", lambda r: int((r <= 10).sum())))
               .reset_index().sort_values("mean_rank"))
    save_csv(per_model.sort_values(["model", "rank"]), "importance_by_model.csv")
    save_csv(overall, "importance_overall.csv")


# ==================== PERMUTATION TEST ====================
def _pooled_auroc(X, y, seed=hp.RANDOM_STATE):
    """Nested CV with an L2 logistic model; C is chosen by inner 5-fold CV. Folds are stratified on y."""
    pred = np.zeros(len(y))
    for tr, te in StratifiedKFold(hp.N_OUTER_FOLDS, shuffle=True, random_state=seed).split(X, y):
        inner = StratifiedKFold(5, shuffle=True, random_state=seed)
        model = make_pipeline(hp.SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegressionCV(Cs=10, cv=inner, scoring="roc_auc", max_iter=5000))
        pred[te] = model.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return hp.auroc(y, pred)


def permutation():
    clf = hp.HypotensionClassifier("main")
    X, y = clf.read_data(clf.data_file)
    X, y = X.values, y.values
    observed = _pooled_auroc(X, y)
    rng = np.random.default_rng(hp.RANDOM_STATE)
    null = []
    for i in range(N_PERMUTATIONS):
        null.append(_pooled_auroc(X, rng.permutation(y)))
        if (i + 1) % 50 == 0:
            print(f"permutation {i + 1}/{N_PERMUTATIONS}", flush=True)
    null = np.array(null)
    save_csv(pd.DataFrame({"permutation": np.arange(1, len(null) + 1), "auroc": null}), "permutation_null.csv")
    save_csv(pd.DataFrame([{
        "model": "L2 logistic, all predictors", "observed_auroc": observed,
        "null_mean": null.mean(), "null_sd": null.std(ddof=1),
        "null_2.5": np.percentile(null, 2.5), "null_97.5": np.percentile(null, 97.5),
        "p_value": (1 + (null >= observed).sum()) / (1 + len(null)), "n_permutations": len(null),
    }]), "permutation_test.csv")


def seeds():
    """How much the pooled AUROC moves with the random seed of the folds (fast models only)."""
    clf = hp.HypotensionClassifier("main")
    X, y = clf.read_data(clf.data_file)
    rows = []
    for seed in range(1, N_SEEDS + 1):
        rows.append({"seed": seed,
                     "auroc_l2_logistic": _pooled_auroc(X.values, y.values, seed),
                     "auroc_clinical": _pooled_auroc_clinical(X[CLINICAL_PREDICTORS].values, y.values, seed)})
        print(f"seed {seed}: {rows[-1]}", flush=True)
    save_csv(pd.DataFrame(rows), "seed_variation.csv")


def _pooled_auroc_clinical(X, y, seed):
    pred = np.zeros(len(y))
    for tr, te in StratifiedKFold(hp.N_OUTER_FOLDS, shuffle=True, random_state=seed).split(X, y):
        model = make_pipeline(hp.SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(penalty=None, max_iter=5000))
        pred[te] = model.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return hp.auroc(y, pred)


# ==================== SAMPLE SIZE ====================
def sample_size():
    """
    Riley et al. (BMJ 2020) criteria for a binary outcome, with the anticipated
    Cox-Snell R2 set to 15% of its maximum, as they suggest when no prior model exists.
    """
    clf = hp.HypotensionClassifier("main")
    _, y = clf.read_data(clf.data_file)
    n, phi = len(y), y.mean()
    ln_null = n * (phi * np.log(phi) + (1 - phi) * np.log(1 - phi))
    max_r2 = 1 - np.exp(2 * ln_null / n)
    r2 = 0.15 * max_r2
    rows = []
    for name, p in (("main", 114), ("procedural", 123), ("clinical", 5)):
        s = 0.9
        n1 = p / ((s - 1) * np.log(1 - r2 / s))                       # expected shrinkage >= 0.9
        s2 = r2 / (r2 + 0.05 * max_r2)                                  # optimism in Nagelkerke R2 <= 0.05
        n2 = p / ((s2 - 1) * np.log(1 - r2 / s2))
        n3 = (1.96 / 0.05) ** 2 * phi * (1 - phi)                       # intercept within +/-0.05
        required = int(np.ceil(max(n1, n2, n3)))
        rows.append({"predictor_set": name, "parameters": p, "n": n, "events": int(y.sum()),
                     "prevalence": phi, "anticipated_r2_cs": r2, "max_r2_cs": max_r2,
                     "n_criterion_1": int(np.ceil(n1)), "n_criterion_2": int(np.ceil(n2)),
                     "n_criterion_3": int(np.ceil(n3)), "required_n": required,
                     "events_per_parameter": min(y.sum(), n - y.sum()) / p})
    save_csv(pd.DataFrame(rows), "sample_size.csv")


# ==================== FIGURES ====================
BLUE, ORANGE, AQUA, GRAY, INK = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919"
FIGURE_MODELS = {"ClinicalLR": ("Clinical logistic (5 predictors)", BLUE),
                 "LogisticRegression": ("Penalized logistic (114 predictors)", ORANGE),
                 "MeanEnsemble": ("Mean of nine ML models", AQUA)}
LABELS = {"LogisticRegression": "Logistic regression", "RandomForest": "Random forest",
          "ExtraTrees": "Extra trees", "GradientBoosting": "Gradient boosting", "NeuralNetwork": "Neural network",
          "MeanEnsemble": "Mean of nine models", "FLAML": "FLAML (AutoML)", "ClinicalLR": "Clinical logistic"}
REDUCTION_MODES = {2: ("SelectKBest, F-test", BLUE), 3: ("SelectKBest, mutual information", ORANGE),
                   1: ("PCA (standardised)", AQUA)}


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(GRAY)
    ax.spines["bottom"].set_color(GRAY)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    print(f"Saved {os.path.join(OUT, name)}.png/.pdf")


def _forest(ax, d, title):
    d = d.sort_values("delta_auroc").reset_index(drop=True)
    yy = np.arange(len(d))
    ax.hlines(yy, d.delta_auroc_ci_low, d.delta_auroc_ci_high, color=INK, linewidth=1.2)
    ax.plot(d.delta_auroc, yy, "o", color=BLUE, markersize=5, markeredgecolor="white", markeredgewidth=1)
    ax.axvline(0, color=GRAY, linewidth=1, linestyle="--")
    ax.set_yticks(yy, [LABELS.get(m, m) for m in d.model])
    ax.set_xlabel("Difference in AUROC (95% CI)", fontsize=9, color=INK)
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "Arial"
    main = pd.read_csv(os.path.join(hp.RESULTS_ROOT, "main", "predictions.csv"))
    main = primary(main)

    # Figure 1: what the nine procedural variables add (paired, same patients and folds).
    comp = primary(pd.read_csv(os.path.join(hp.RESULTS_ROOT, "compare_procedural_vs_main.csv")))
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    _forest(ax, comp, "Procedural minus pre-spinal predictors")
    _save(fig, "figure_procedural_delta")
    plt.close(fig)

    # Figure 2: ROC, calibration and decision curves for three prespecified models.
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5))
    cal = primary(pd.read_csv(os.path.join(hp.RESULTS_ROOT, "main", "calibration_curve.csv")))
    nb = primary(pd.read_csv(os.path.join(hp.RESULTS_ROOT, "main", "net_benefit.csv")))
    summary = primary(pd.read_csv(os.path.join(hp.RESULTS_ROOT, "main", "summary.csv"))).set_index("model")
    for model, (label, color) in FIGURE_MODELS.items():
        g = main[main.model == model]
        y, p = g.y_true.values, g.y_pred.values
        order = np.argsort(-p)
        tpr = np.r_[0, np.cumsum(y[order]) / y.sum()]
        fpr = np.r_[0, np.cumsum(1 - y[order]) / (1 - y).sum()]
        axes[0].plot(fpr, tpr, color=color, linewidth=2, label=f"{label}, AUROC {summary.loc[model, 'auroc']:.2f}")
        c = cal[cal.model == model]
        axes[1].plot(c.mean_predicted, c.observed, "-o", color=color, linewidth=2, markersize=5,
                     markeredgecolor="white", markeredgewidth=1)
        b = nb[(nb.model == model) & (nb.threshold <= 0.8)]
        axes[2].plot(b.threshold, b.net_benefit_model, color=color, linewidth=2)
    b = nb[(nb.model == "ClinicalLR") & (nb.threshold <= 0.8)]
    axes[2].plot(b.threshold, b.net_benefit_treat_all, color=GRAY, linewidth=1.5, linestyle="--", label="Treat all")
    axes[2].axhline(0, color=GRAY, linewidth=1.5, linestyle=":", label="Treat none")
    axes[0].plot([0, 1], [0, 1], color=GRAY, linewidth=1, linestyle="--")
    axes[1].plot([0, 1], [0, 1], color=GRAY, linewidth=1, linestyle="--")
    axes[0].set(xlabel="1 - specificity", ylabel="Sensitivity")
    axes[1].set(xlabel="Predicted risk", ylabel="Observed proportion",
                xlim=(0, 1), ylim=(0, 1))
    axes[2].set(xlabel="Threshold probability", ylabel="Net benefit", ylim=(-0.05, 0.6))
    for ax, title in zip(axes, ["Discrimination", "Calibration (tenths of risk)", "Decision curve"]):
        _style(ax)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.xaxis.label.set_fontsize(9)
        ax.yaxis.label.set_fontsize(9)
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    axes[2].legend(fontsize=7, frameon=False, loc="upper right")
    fig.text(0.01, -0.03, "Pooled out-of-fold predictions, 370 patients, 5 outer folds; predictors include syndecan-1.",
             fontsize=7, color="#666666")
    fig.tight_layout()
    _save(fig, "figure_performance")
    plt.close(fig)

    # Figure 3: permutation importance, mean over eight models and five folds.
    imp = pd.read_csv(os.path.join(OUT, "importance_overall.csv")).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.barh(imp.feature, imp.mean_importance, color=BLUE, height=0.7)
    ax.axvline(0, color=GRAY, linewidth=1)
    ax.set_xlabel("Mean drop in held-out AUROC when permuted", fontsize=9, color=INK)
    ax.set_title("Top 15 predictors by mean rank across eight models", fontsize=9, color=INK, loc="left")
    _style(ax)
    ax.grid(axis="y", visible=False)
    _save(fig, "figure_importance")
    plt.close(fig)

    # Supplementary: feature selection and reduction against all predictors, per model.
    table = pd.read_csv(os.path.join(hp.RESULTS_ROOT, "main", "summary.csv"))
    table = table[table.syndecan == 1]
    dims = sorted(table[table.feature_mode.isin(list(REDUCTION_MODES))].feat_dim.unique())
    xpos = {d: i for i, d in enumerate(dims)}
    x_all = len(dims)
    models = [c["name"] for c in hp.HypotensionClassifier.MODELS_CONFIG.values()]
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 7.4), sharex=True, sharey=True)
    offsets = np.linspace(-0.12, 0.12, len(REDUCTION_MODES))
    for ax, model in zip(axes.flat, models):
        t = table[table.model == model]
        full = t[t.feature_mode == 0].iloc[0]
        ax.axhline(full.auroc, color=GRAY, linewidth=1, linestyle="--")
        ax.vlines(x_all, full.auroc_ci_low, full.auroc_ci_high, color=GRAY, linewidth=1.2)
        ax.plot(x_all, full.auroc, "o", color=GRAY, markersize=5, markeredgecolor="white", markeredgewidth=0.8)
        for offset, (mode, (label, color)) in zip(offsets, REDUCTION_MODES.items()):
            m = t[t.feature_mode == mode].sort_values("feat_dim")
            x = np.array([xpos[d] for d in m.feat_dim]) + offset
            ax.vlines(x, m.auroc_ci_low, m.auroc_ci_high, color=color, linewidth=1, alpha=0.6)
            ax.plot(x, m.auroc, "-o", color=color, linewidth=1.5, markersize=4, markeredgecolor="white",
                    markeredgewidth=0.8, label=label)
        ax.set_title(LABELS.get(model, model), loc="left", fontsize=9, color=INK)
        _style(ax)
        ax.grid(axis="x", visible=False)
    for ax in axes[-1]:
        ax.set_xticks(list(range(len(dims))) + [x_all], [str(int(d)) for d in dims] + ["All\n(114)"])
        ax.set_xlabel("Number of predictors or components", fontsize=8, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("AUROC (95% CI)", fontsize=8, color=INK)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=GRAY, marker="o", linestyle="--", markeredgecolor="white"))
    labels.append("All predictors, no reduction")
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=7.5, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.text(0.01, -0.07, "Pooled out-of-fold predictions, 370 patients, 5 outer folds; selection and reduction were "
             "fitted inside each training fold. Predictors include syndecan-1.", fontsize=7, color="#666666")
    fig.tight_layout()
    _save(fig, "figure_feature_reduction")
    plt.close(fig)

    # Supplementary: bootstrap rainclouds of the same configurations, one figure per metric.
    from scipy.stats import gaussian_kde
    preds = main[main.model.isin(models)]
    preds = pd.concat([preds, primary_free(pd.read_csv(os.path.join(hp.RESULTS_ROOT, "main", "predictions.csv")), models)])
    boot = hp.bootstrap_indices(preds.row.nunique())
    width = 0.8 / (len(REDUCTION_MODES) + 1)
    for metric, func in (("AUROC", hp.auroc), ("AUPRC", hp.auprc)):
        fig, axes = plt.subplots(3, 3, figsize=(9.6, 8.0), sharex=True, sharey=True)
        grid = np.linspace(0.3, 0.95, 300)
        for ax, model in zip(axes.flat, models):
            cells = [(x_all, 0, -1, GRAY)] + [
                (xpos[d] + (j - (len(REDUCTION_MODES) - 1) / 2) * width, mode, d, color)
                for j, (mode, (_, color)) in enumerate(REDUCTION_MODES.items()) for d in dims]
            for x0, mode, dim, color in cells:
                g = preds[(preds.model == model) & (preds.feature_mode == mode) & (preds.feat_dim == dim)].sort_values("row")
                if g.empty:
                    continue
                y, p = g.y_true.values, g.y_pred.values
                values = np.array([func(y[i], p[i]) for i in boot])
                density = gaussian_kde(values)(grid)
                keep = density > 0.01 * density.max()
                right = x0 + 0.9 * width * density[keep] / density.max()
                ax.fill_betweenx(grid[keep], x0, right, color=color, alpha=0.35, linewidth=0)
                ax.plot(right, grid[keep], color=color, linewidth=0.8)
                low, high = np.percentile(values, [2.5, 97.5])
                ax.vlines(x0, low, high, color=INK, linewidth=0.8)
                ax.plot(x0, func(y, p), "o", color=color, markersize=3.5, markeredgecolor=INK, markeredgewidth=0.6)
            ax.set_title(LABELS.get(model, model), loc="left", fontsize=9, color=INK)
            _style(ax)
            ax.grid(axis="x", visible=False)
        for ax in axes[-1]:
            ax.set_xticks(list(range(len(dims))) + [x_all], [str(int(d)) for d in dims] + ["All\n(114)"])
            ax.set_xlabel("Number of predictors or components", fontsize=8, color=INK)
        for ax in axes[:, 0]:
            ax.set_ylabel(f"{metric} (95% bootstrap CI)", fontsize=8, color=INK)
        handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", markeredgecolor=INK) for _, c in REDUCTION_MODES.values()]
        handles.append(plt.Line2D([], [], color=GRAY, marker="o", linestyle="", markeredgecolor=INK))
        fig.legend(handles, [l for l, _ in REDUCTION_MODES.values()] + ["All predictors, no reduction"],
                   loc="lower center", ncol=len(handles), fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.03))
        fig.text(0.01, -0.07, "Internal validation: pooled out-of-fold predictions, 370 patients, 5 outer folds; "
                 "2000 bootstrap resamples. Predictors include syndecan-1.", fontsize=7, color="#666666")
        fig.tight_layout()
        _save(fig, f"figure_feature_reduction_raincloud_{metric.lower()}")
        plt.close(fig)

    # Supplementary: permutation null distribution.
    null = pd.read_csv(os.path.join(OUT, "permutation_null.csv")).auroc
    test = pd.read_csv(os.path.join(OUT, "permutation_test.csv")).iloc[0]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.hist(null, bins=25, color=GRAY, edgecolor="white", linewidth=1)
    ax.axvline(test.observed_auroc, color=BLUE, linewidth=2)
    ax.text(test.observed_auroc, ax.get_ylim()[1] * 0.95, f"  observed {test.observed_auroc:.3f}\n  p = {test.p_value:.3f}",
            fontsize=8, color=INK, va="top")
    ax.set_xlabel(f"Pooled AUROC under {int(test.n_permutations)} permuted outcomes", fontsize=9, color=INK)
    ax.set_ylabel("Permutations", fontsize=9, color=INK)
    ax.set_title("Permutation test, penalized logistic model", fontsize=9, color=INK, loc="left")
    _style(ax)
    _save(fig, "figure_permutation_null")
    plt.close(fig)


if __name__ == "__main__":
    steps = {"clinical": clinical, "importance": importance, "permutation": permutation, "seeds": seeds,
             "sample_size": sample_size, "figures": figures}
    for name in (list(steps) if sys.argv[1] == "all" else [sys.argv[1]]):
        steps[name]()
