"""Raincloud figures by method set, with AUROC and AUPRC from 2000 bootstrap resamples.

  1 all predictors: eight models (penalized logistic left out), their mean, the mean of the best three
    and the clinical model, internal beside temporal validation
  2 SelectKBest (F-test, mutual information), internal validation
  3 PCA on standardised predictors, internal validation
  2b the best k of each reduction method per model, internal validation
  4 the best entry of each set beside the clinical model, internal validation

"Best 3" is the mean of the three models with the highest pooled internal AUROC in that configuration;
for temporal validation the three chosen on internal validation are used. The best entries are chosen on
the same patients they are scored on, so they are optimistic and exploratory.

Usage: python diagnostics/method_figures.py
"""

import os

import numpy as np
import pandas as pd

import temporal_validation as tv  # sets up paths; its RESULTS_ROOT is results/temporal

hp = tv.hp
import paper_analyses as pa  # noqa: E402

MODELS = [c["name"] for c in hp.HypotensionClassifier.MODELS_CONFIG.values() if c["name"] != "LogisticRegression"]
K_COLORS = {5: "#9cc3f0", 10: "#5c9ee8", 20: "#257de0", 50: "#174f8f"}
NAMES = {"ClinicalLR": "Clinical logistic", "Mean8": "Mean of 8 models", "Best3": "Mean of best 3"}
FONT = 8


def add_ensembles(long, best3=None):
    """Mean of the eight models and of the best three, per configuration."""
    out, chosen = [long], {}
    keys = ["row", "fold", "syndecan", "feature_mode", "feat_dim", "y_true"]
    for (mode, dim), g in long[long.model.isin(MODELS)].groupby(["feature_mode", "feat_dim"]):
        if g.model.nunique() != len(MODELS):
            continue
        out.append(g.groupby(keys, as_index=False).y_pred.mean().assign(model="Mean8"))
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


def finish(ax, metric, title, labels, ylabel=True, rotate=True):
    ax.set_title(title, loc="left", fontsize=9, color=pa.INK)
    if rotate:
        ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right", rotation_mode="anchor", fontsize=FONT)
    else:
        ax.set_xticks(range(len(labels)), labels, fontsize=FONT)
    if ylabel:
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
    temporal, _ = add_ensembles(temporal, best3={(0, -1): chosen[(0, -1)]})
    bi, bt = bootstrap(internal), bootstrap(temporal)

    order = sorted(MODELS, key=lambda m: -bi[(m, 0, -1)]["AUROC"][0])
    entries = ["ClinicalLR", "Mean8", "Best3"] + order
    labels = [NAMES.get(m, pa.LABELS.get(m, m)) for m in entries]
    best3_main = ", ".join(pa.LABELS.get(m, m) for m in chosen[(0, -1)])
    selection_note = ("Mean of best 3: the three models with the highest pooled internal AUROC in that configuration; "
                      "chosen on the same patients, so optimistic. Penalized logistic regression is not shown. "
                      "Predictors include syndecan-1; 2000 bootstrap resamples.")

    # 1: all predictors, internal beside temporal.
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 8.4), sharey="row")
    for row, metric in enumerate(("AUROC", "AUPRC")):
        for col, (name, b, n, events) in enumerate((("Internal validation", bi, 370, 210),
                                                    ("Temporal validation", bt, 74, 42))):
            ax = axes[row, col]
            for x0, m in enumerate(entries):
                est, values = b[(m, 0, -1)][metric]
                cloud(ax, x0, est, values, entry_color(m), 0.6)
            finish(ax, metric, f"{name}: {metric}\n{n} patients, {events} with hypotension", labels, col == 0)
            ax.set_ylim(0.25, 0.95)
    note(fig, f"All 114 predictors. Best 3 = {best3_main}, chosen on internal validation and used unchanged on "
              "the temporal set. " + selection_note)
    fig.tight_layout()
    pa._save(fig, "figure_set1_all_predictors")
    plt.close(fig)

    # 2 and 3: feature selection and PCA, one column per method, clouds coloured by k.
    model_entries = ["Mean8", "Best3"] + order
    model_labels = [NAMES.get(m, pa.LABELS.get(m, m)) for m in model_entries]
    offsets = dict(zip(K_COLORS, np.linspace(-0.33, 0.27, len(K_COLORS))))
    for name, methods in (("figure_set2_feature_selection", {2: "SelectKBest, F-test", 3: "SelectKBest, mutual information"}),
                          ("figure_set3_pca", {1: "PCA on standardised predictors"})):
        fig, axes = plt.subplots(2, len(methods), figsize=(6.2 * len(methods), 8.4), sharey="row", squeeze=False)
        for row, metric in enumerate(("AUROC", "AUPRC")):
            for col, (mode, title) in enumerate(methods.items()):
                ax = axes[row, col]
                for x0, m in enumerate(model_entries):
                    full = bi[(m, 0, -1)][metric][0]
                    ax.hlines(full, x0 - 0.42, x0 + 0.42, color=pa.GRAY, linewidth=1, linestyle="--")
                    for k, color in K_COLORS.items():
                        est, values = bi[(m, mode, k)][metric]
                        cloud(ax, x0 + offsets[k], est, values, color, 0.13)
                finish(ax, metric, f"{title}: {metric}\nInternal validation, 370 patients", model_labels, col == 0)
                ax.set_ylim(0.3, 0.9)
        handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", markeredgecolor=pa.INK) for c in K_COLORS.values()]
        handles.append(plt.Line2D([], [], color=pa.GRAY, linestyle="--"))
        fig.legend(handles, [f"k = {k}" for k in K_COLORS] + ["All 114 predictors"], loc="lower center",
                   ncol=len(handles), fontsize=FONT, frameon=False, bbox_to_anchor=(0.5, -0.04))
        note(fig, selection_note, y=-0.075)
        fig.tight_layout()
        pa._save(fig, name)
        plt.close(fig)

    # 2b: the best k of each reduction method per model, chosen by internal AUROC.
    methods = {2: ("F-test", pa.BLUE), 3: ("mutual information", pa.ORANGE), 1: ("PCA", pa.AQUA)}
    method_offsets = dict(zip(methods, (-0.25, 0.0, 0.25)))
    best_k = {(m, mode): max(K_COLORS, key=lambda k: bi[(m, mode, k)]["AUROC"][0])
              for m in model_entries for mode in methods}
    fig, axes = plt.subplots(2, 1, figsize=(10.0, 8.6))
    for ax, metric in zip(axes, ("AUROC", "AUPRC")):
        for x0, m in enumerate(model_entries):
            ax.hlines(bi[(m, 0, -1)][metric][0], x0 - 0.42, x0 + 0.42, color=pa.GRAY, linewidth=1, linestyle="--")
            for mode, (_, color) in methods.items():
                k = best_k[(m, mode)]
                est, values = bi[(m, mode, k)][metric]
                cloud(ax, x0 + method_offsets[mode], est, values, color, 0.2)
                ax.text(x0 + method_offsets[mode], np.percentile(values, 97.5) + 0.006, f"k={k}", fontsize=6,
                        color=pa.INK, ha="center", va="bottom")
        finish(ax, metric, f"{metric}: best k per method and model\nInternal validation, 370 patients", model_labels)
        ax.set_ylim(0.35, 0.85)
    handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", markeredgecolor=pa.INK) for _, c in methods.values()]
    handles.append(plt.Line2D([], [], color=pa.GRAY, linestyle="--"))
    fig.legend(handles, [f"SelectKBest, {n}" if mode != 1 else "PCA (standardised)" for mode, (n, _) in methods.items()]
               + ["All 114 predictors"], loc="lower center", ncol=len(handles), fontsize=FONT, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    note(fig, "The label above each point is k (predictors kept or components), chosen as the one with the highest "
              "pooled internal AUROC; the AUPRC row shows the same configurations. Chosen and scored on the same "
              "patients, so optimistic. " + selection_note, y=-0.085)
    fig.tight_layout()
    pa._save(fig, "figure_set2b_best_reduction")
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
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    colors = [pa.BLUE, pa.ORANGE, "#174f8f", pa.AQUA]
    for ax, metric in zip(axes, ("AUROC", "AUPRC")):
        for x0, ((_, key), color) in enumerate(zip(picks, colors)):
            est, values = bi[key][metric]
            cloud(ax, x0, est, values, color, 0.55)
            ax.text(x0 - 0.08, est, f"{est:.3f}", fontsize=7, color=pa.INK, ha="right", va="center")
        finish(ax, metric, f"{metric}: best of each set\nInternal validation, 370 patients", [p[0] for p in picks],
               rotate=False)
        ax.set_ylim(0.4, 0.85)
    note(fig, "The best entry of each set is the one with the highest pooled internal AUROC among single models, "
              "Mean of 8 and Mean of best 3; it is chosen and scored on the same patients, so it is optimistic. "
              "Predictors include syndecan-1; 2000 bootstrap resamples.")
    fig.tight_layout()
    pa._save(fig, "figure_set4_best_of_each")
    plt.close(fig)

    for (mode, dim), top in sorted(chosen.items()):
        print(f"best 3, mode {mode}, k {dim}: {top}")
    for label, key in picks:
        print(label.replace("\n", " "), {m: round(bi[key][m][0], 3) for m in ("AUROC", "AUPRC")})


if __name__ == "__main__":
    main()
