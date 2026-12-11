"""Where did the earlier AUROC of 0.69 come from?

Steps from the first pipeline (205e1a6) to the current one, one change at a time,
for LightGBM with all predictors and syndecan-1 on the v2 data:

  A       tuned on the reported outer fold, old search space, class weighting, 10 folds
  A_perm  A with a permuted outcome
  B       tuned by inner 5-fold CV, old search space, class weighting, 10 folds
  C       B without class weighting
  D       current pipeline, 10 outer folds
  E       current pipeline, 5 outer folds (results/main)

Usage: python diagnostics/tuning_ablation.py ARM   (then: python diagnostics/tuning_ablation.py summary)
"""

import glob
import json
import os
import sys

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import hypotension_pipeline as hp  # noqa: E402

OUT = os.path.join(ROOT, "results", "diagnostics")
SEED = 42
N_TRIALS = 200  # the first pipeline used 200 trials for LightGBM
N_JOBS = 4


def load(permute):
    d = pd.read_excel(os.path.join(ROOT, hp.EXPERIMENTS["main"]["data"]))
    y = d.pop(hp.TARGET_COLUMN).values.astype(int)
    if permute:
        y = np.random.default_rng(SEED).permutation(y)
    return d.apply(pd.to_numeric, errors="coerce").values, y


def old_model(trial, y_train, class_weight):
    """The LightGBM search space of the first pipeline."""
    pw = (y_train == 0).sum() / (y_train == 1).sum() if class_weight else 1.0
    return LGBMClassifier(
        n_estimators=trial.suggest_int("n_estimators", 200, 3000, step=100),
        max_depth=trial.suggest_int("max_depth", 3, 20),
        learning_rate=trial.suggest_float("learning_rate", 1e-5, 0.5, log=True),
        num_leaves=trial.suggest_int("num_leaves", 20, 300),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-5, 100, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-5, 100, log=True),
        min_child_samples=trial.suggest_int("min_child_samples", 5, 100),
        min_child_weight=trial.suggest_float("min_child_weight", 1e-5, 10, log=True),
        scale_pos_weight=pw, random_state=SEED, n_jobs=N_JOBS, verbose=-1,
    )


def fit_predict(model, X_train, y_train, X_test):
    imputer = SimpleImputer(strategy="median").fit(X_train)
    model.fit(imputer.transform(X_train), y_train)
    return model.predict_proba(imputer.transform(X_test))[:, 1]


def run_old(arm):
    X, y = load(permute=arm == "A_perm")
    tune_on_test = arm in ("A", "A_perm")
    class_weight = arm != "C"
    os.makedirs(os.path.join(OUT, arm), exist_ok=True)
    folds = StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, y)
    for fold, (tr, te) in enumerate(folds, 1):
        path = os.path.join(OUT, arm, f"fold{fold}.json")
        if os.path.exists(path):
            continue

        def objective(trial):
            if tune_on_test:
                return roc_auc_score(y[te], fit_predict(old_model(trial, y[tr], class_weight), X[tr], y[tr], X[te]))
            inner = StratifiedKFold(5, shuffle=True, random_state=SEED).split(X[tr], y[tr])
            return np.mean([
                roc_auc_score(y[tr][b], fit_predict(old_model(trial, y[tr][a], class_weight), X[tr][a], y[tr][a], X[tr][b]))
                for a, b in inner
            ])

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.optimize(objective, n_trials=N_TRIALS)
        best = optuna.trial.FixedTrial(study.best_params)
        p = fit_predict(old_model(best, y[tr], class_weight), X[tr], y[tr], X[te])
        with open(path + ".tmp", "w") as f:
            json.dump({"row": te.tolist(), "y_true": y[te].tolist(), "y_pred": p.tolist(), "best_params": study.best_params}, f)
        os.replace(path + ".tmp", path)
        print(f"{arm} fold {fold}: AUROC {roc_auc_score(y[te], p):.3f}", flush=True)


def run_current_10fold():
    hp.N_OUTER_FOLDS = 10
    hp.RESULTS_ROOT = os.path.join(OUT, "D")
    clf = hp.HypotensionClassifier("main")
    for fold in range(1, 11):
        clf.run_call(6, True, fold, 0)  # 6 = LightGBM


def arm_predictions(arm):
    if arm in ("D", "E"):
        base = os.path.join(OUT, "D") if arm == "D" else hp.RESULTS_ROOT
        files = glob.glob(os.path.join(base, "main", "with_syndecan_1", "predictions", "*LightGBM_nofeat*.npy"))
        parts = []
        for f in files:
            r = np.load(f, allow_pickle=True).item()
            parts.append(pd.DataFrame({"fold": r["fold"], "y_true": r["y_true"], "y_pred": r["y_pred_proba"]}))
    else:
        parts = []
        for f in glob.glob(os.path.join(OUT, arm, "fold*.json")):
            r = json.load(open(f))
            parts.append(pd.DataFrame({"fold": int(os.path.basename(f)[4:-5]), "y_true": r["y_true"], "y_pred": r["y_pred"]}))
    return pd.concat(parts) if parts else None


def summary():
    rows = []
    for arm in ("A", "A_perm", "B", "C", "D", "E"):
        g = arm_predictions(arm)
        if g is None:
            continue
        fold_auc = g.groupby("fold").apply(lambda d: roc_auc_score(d.y_true, d.y_pred), include_groups=False)
        rows.append({
            "arm": arm, "folds_done": len(fold_auc),
            "auroc_fold_mean": fold_auc.mean(), "auroc_fold_sd": fold_auc.std(ddof=1),
            "auroc_pooled": hp.auroc(g.y_true.values, g.y_pred.values),
        })
    s = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    s.to_csv(os.path.join(OUT, "tuning_ablation_summary.csv"), index=False)
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    arm = sys.argv[1]
    if arm == "summary":
        summary()
    elif arm == "D":
        run_current_10fold()
    else:
        run_old(arm)
