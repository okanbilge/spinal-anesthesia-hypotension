"""Raincloud figures by method set, with AUROC and AUPRC from 2000 bootstrap resamples.

  1 all predictors: eight models (penalized logistic left out), their mean, the mean of the best three
    and the clinical model
  2 the same entries at their best SelectKBest configuration (F-test or mutual information, k)
  3 the same entries at their best PCA configuration (k)
  4 the best entry of each set beside the clinical model
Each figure has AUPRC on the left and AUROC on the right, internal validation above and temporal validation below.

"Best 3" is the mean of the three models with the highest pooled internal AUROC in that configuration;
for temporal validation the three chosen on internal validation are used. The best entries are chosen on
the same patients they are scored on internally, so those scores are optimistic and exploratory. Temporal
validation is the last 20% of patients by enrolment (diagnostics/temporal_validation.py); the best feature
selection and PCA configurations are scored there with `temporal_validation.py reduction`.

Usage: python diagnostics/method_figures.py
"""

import os

import numpy as np
import pandas as pd

import temporal_validation as tv  # sets up paths; its RESULTS_ROOT is results/temporal

hp = tv.hp
import paper_analyses as pa  # noqa: E402

MODELS = [c["name"] for c in hp.HypotensionClassifier.MODELS_CONFIG.values() if c["name"] != "LogisticRegression"]
NAMES = {"ClinicalLR": "Clinical logistic", "Mean8": "Mean of 8 models", "Best3": "Mean of best 3"}
FONT = 8
# AUPRC on the left, AUROC on the right; internal validation above, temporal validation below.
METRICS = ("AUPRC", "AUROC")


def validations(internal, external):
    return (("Internal validation", internal, 370, 210), ("Temporal validation", external, 74, 42))


def add_ensembles(long, best3=None):
    """Mean of the eight models and of the best three, per configuration."""
    out, chosen = [long], {}
    keys = ["row", "fold", "syndecan", "feature_mode", "feat_dim", "y_true"]
    for (mode, dim), g in long[long.model.isin(MODELS)].groupby(["feature_mode", "feat_dim"]):
        if g.model.nunique() == len(MODELS):
            out.append(g.groupby(keys, as_index=False).y_pred.mean().assign(model="Mean8"))
        if best3 is not None:
            if (mode, dim) not in best3 or not set(best3[(mode, dim)]) <= set(g.model):
                continue
        elif g.model.nunique() != len(MODELS):
            continue
        if best3 is None:
            score = {m: hp.auroc(d.sort_values("row").y_true.values, d.sort_values("row").y_pred.values)
                     for m, d in g.groupby("model")}
            top = sorted(score, key=score.get, reverse=True)[:3]
        else:
            top = best3[(mode, dim)]
        chosen[(mode, dim)] = top
        out.append(g[g.model.isin(top)].groupby(keys, as_index=False).y_pred.mean().assign(model="Best3"))
    return pd.concat(out, ignore_index=True), chosen


def bootstrap(long):
    """{(model, mode, dim): {metric: (estimate, resamples)}}"""
    boot = hp.bootstrap_indices(long.row.nunique())
    out = {}
    for (model, mode, dim), g in long.groupby(["model", "feature_mode", "feat_dim"]):
        g = g.sort_values("row")
        y, p = g.y_true.values, g.y_pred.values
        out[(model, mode, dim)] = {name: (f(y, p), np.array([f(y[i], p[i]) for i in boot]))
                                   for name, f in (("AUROC", hp.auroc), ("AUPRC", hp.auprc))}
    return out


def cloud(ax, x0, estimate, values, color, width):
    from scipy.stats import gaussian_kde
    grid = np.linspace(0.2, 1.0, 400)
    density = gaussian_kde(values)(grid)
    keep = density > 0.01 * density.max()
    right = x0 + width * density[keep] / density.max()
    ax.fill_betweenx(grid[keep], x0, right, color=color, alpha=0.35, linewidth=0)
    ax.plot(right, grid[keep], color=color, linewidth=0.9)
    low, high = np.percentile(values, [2.5, 97.5])
    ax.vlines(x0, low, high, color=pa.INK, linewidth=0.9)
    ax.plot(x0, estimate, "o", color=color, markersize=4.5, markeredgecolor=pa.INK, markeredgewidth=0.7)


def entry_color(model):
    return {"ClinicalLR": pa.BLUE, "Mean8": pa.AQUA, "Best3": pa.ORANGE}.get(model, pa.GRAY)


def finish(ax, metric, title, labels, rotate=True):
    ax.set_title(title, loc="left", fontsize=9, color=pa.INK)
    if rotate:
        ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", rotation_mode="anchor", fontsize=FONT)
    else:
        ax.set_xticks(range(len(labels)), labels, fontsize=FONT)
    ax.set_ylabel(f"{metric} (point estimate, 95% bootstrap CI)", fontsize=FONT, color=pa.INK)
    ax.set_xlim(-0.5, len(labels) - 0.1)
    pa._style(ax)
    ax.grid(axis="x", visible=False)


def note(fig, text, y=-0.01):
    fig.text(0.01, y, text, fontsize=7, color="#666666", wrap=True)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Arial"

    internal = pd.read_csv(os.path.join(tv.ROOT, "results", "main", "predictions.csv"))
    internal = internal[(internal.syndecan == 1) & internal.model.isin(MODELS + ["ClinicalLR"])]
    internal, chosen = add_ensembles(internal)
    temporal = tv.validation_predictions("main")
    temporal = temporal[temporal.model.isin(MODELS + ["ClinicalLR"])]
    temporal, _ = add_ensembles(temporal, best3=chosen)
    bi, bt = bootstrap(internal), bootstrap(temporal)

    # One table with every estimate and CI shown in these figures.
    rows = [dict(validation=v, model=m, feature_mode=mode, feat_dim=dim, metric=metric, estimate=est,
                 ci_low=np.percentile(vals, 2.5), ci_high=np.percentile(vals, 97.5))
            for v, b in (("internal", bi), ("temporal", bt)) for (m, mode, dim), d in b.items()
            for metric, (est, vals) in d.items()]
    pd.DataFrame(rows).to_csv(os.path.join(pa.OUT, "method_figures_estimates.csv"), index=False)

    order = sorted(MODELS, key=lambda m: -bi[(m, 0, -1)]["AUROC"][0])
    entries = ["ClinicalLR", "Mean8", "Best3"] + order
    labels = [NAMES.get(m, pa.LABELS.get(m, m)) for m in entries]
    best3_main = ", ".join(pa.LABELS.get(m, m) for m in chosen[(0, -1)])
    selection_note = ("Mean of best 3: the three models with the highest pooled internal AUROC in that configuration; "
                      "chosen on the same patients, so optimistic. Penalized logistic regression is not shown. "
                      "Predictors include syndecan-1; 2000 bootstrap resamples.")

    # 1: all predictors, internal beside external.
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.4), sharey=True)
    for row, (name, b, n, events) in enumerate(validations(bi, bt)):
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            for x0, m in enumerate(entries):
                est, values = b[(m, 0, -1)][metric]
                cloud(ax, x0, est, values, entry_color(m), 0.6)
            finish(ax, metric, f"{name}: {metric}\n{n} patients, {events} with hypotension", labels)
            ax.set_ylim(0.25, 0.95)
    note(fig, f"All 114 predictors. Best 3 = {best3_main}, chosen on internal validation and used unchanged on "
              "the temporal validation set (last 74 patients by enrolment). " + selection_note)
    fig.tight_layout()
    pa._save(fig, "figure_set1_all_predictors")
    plt.close(fig)

    # 2 and 3: the same entries as figure 1, each at its best feature selection or PCA configuration.
    short = {1: "PCA", 2: "F-test", 3: "MI"}
    for name, modes, title in (("figure_set2_feature_selection", (2, 3), "Best feature selection"),
                               ("figure_set3_pca", (1,), "Best PCA")):
        picked = {m: max((key for key in bi if key[0] == m and key[1] in modes), key=lambda key: bi[key]["AUROC"][0])
                  for m in entries if m != "ClinicalLR"}
        picked["ClinicalLR"] = ("ClinicalLR", 0, -1)
        fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.8), sharey=True)
        for row, (vname, b, n, events) in enumerate(validations(bi, bt)):
            for col, metric in enumerate(METRICS):
                ax = axes[row, col]
                for x0, m in enumerate(entries):
                    key = picked[m]
                    if key not in b:
                        continue
                    est, values = b[key][metric]
                    cloud(ax, x0, est, values, entry_color(m), 0.6)
                    if m != "ClinicalLR":
                        tag = f"{short[key[1]]}\nk={int(key[2])}" if len(modes) > 1 else f"k={int(key[2])}"
                        ax.text(x0, np.percentile(values, 97.5) + 0.008, tag, fontsize=6.5, color=pa.INK,
                                ha="center", va="bottom")
                finish(ax, metric, f"{title}, {vname.lower()}: {metric}\n{n} patients, {events} with hypotension",
                       labels)
                ax.set_ylim(0.25, 0.98)
        what = ("F-test or MI (mutual information), SelectKBest" if len(modes) > 1
                else "PCA on standardised predictors")
        note(fig, f"{what}; each entry is shown at the configuration with its highest pooled internal AUROC "
                  "(label above the point); the AUPRC panels and the temporal row show the same configuration, "
                  "with models built on the first 296 patients and scored once on the last 74 by enrolment. "
                  "Clinical logistic is unchanged (5 columns). " + selection_note, y=-0.05)
        fig.tight_layout()
        pa._save(fig, name)
        plt.close(fig)

    # 4: the best entry of each set by internal AUROC, beside the clinical model.
    sets = {"All predictors": [0], "Feature selection": [2, 3], "PCA": [1]}
    mode_names = {0: "all predictors", 1: "PCA", 2: "F-test", 3: "mutual information"}
    picks = [("Clinical logistic\n(reference)", ("ClinicalLR", 0, -1))]
    for set_name, modes in sets.items():
        candidates = [key for key in bi if key[1] in modes and key[0] != "ClinicalLR"]
        best = max(candidates, key=lambda key: bi[key]["AUROC"][0])
        model, mode, dim = best
        detail = mode_names[mode] + ("" if dim == -1 else f", k = {int(dim)}")
        picks.append((f"Best: {set_name}\n{NAMES.get(model, pa.LABELS.get(model, model))}\n({detail})", best))
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.6), sharey=True)
    colors = [pa.BLUE, pa.ORANGE, "#174f8f", pa.AQUA]
    for row, (name, b, n, events) in enumerate(validations(bi, bt)):
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            for x0, ((_, key), color) in enumerate(zip(picks, colors)):
                if key not in b:
                    continue
                est, values = b[key][metric]
                cloud(ax, x0, est, values, color, 0.55)
                ax.text(x0 - 0.08, est, f"{est:.3f}", fontsize=7, color=pa.INK, ha="right", va="center")
            finish(ax, metric, f"{name}: {metric}\n{n} patients, {events} with hypotension", [p[0] for p in picks],
                   rotate=False)
            ax.set_ylim(0.3, 0.95)
    note(fig, "The best entry of each set is the one with the highest pooled internal AUROC among single models, "
              "Mean of 8 and Mean of best 3; internally it is chosen and scored on the same patients, so it is "
              "optimistic. The same configurations, with models built on the first 296 patients, are scored once on "
              "the temporal validation set (last 74 patients by enrolment). Predictors include syndecan-1; 2000 bootstrap "
              "resamples.", y=-0.03)
    fig.tight_layout()
    pa._save(fig, "figure_set4_best_of_each")
    plt.close(fig)

    for (mode, dim), top in sorted(chosen.items()):
        print(f"best 3, mode {mode}, k {dim}: {top}")
    for label, key in picks:
        print(label.replace("\n", " "), {m: round(bi[key][m][0], 3) for m in ("AUROC", "AUPRC")})


if __name__ == "__main__":
    main()
