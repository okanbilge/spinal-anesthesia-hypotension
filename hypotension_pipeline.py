#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Machine learning pipeline for the pre-induction prediction of post-spinal
hypotension in cesarean delivery.

Nine classifiers are evaluated by nested cross-validation. One stratified
5-fold outer split (seed 42) is shared by every model and by both data files; within each outer
training fold, Optuna tunes the hyperparameters by stratified 5-fold inner
cross-validation, and the outer validation fold is used only to evaluate the
refitted model. Each experiment writes to results/<experiment>/.

See README.md for usage.
"""
import argparse
import glob
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime
from functools import partial

import numpy as np
import pandas as pd
import sklearn
import xgboost
import lightgbm
import catboost
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
)
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import optuna
from optuna.samplers import TPESampler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_ROOT = os.path.join(PROJECT_ROOT, "results")

# One seed for everything: outer and inner folds, Optuna, the models, the
# outcome permutation of the negative control and the bootstrap.
RANDOM_STATE = 42
N_OUTER_FOLDS = 5
N_BOOTSTRAP = 2000

# The two data files have the same rows, row order and outcome; the
# procedural file adds 9 variables set during the spinal procedure.
EXPERIMENTS = {
    # Primary analysis: 114 predictors known before spinal injection.
    "ana_v2": {
        "data": "data/okan_dataset_ana_v2.xlsx",
        "syndecan": (1, 0),
        "feature_modes": (0, 1, 2, 3),
        "permute_outcome": False,
    },
    # Sensitivity analysis: the same 114 + 9 procedural variables.
    "islemsel_v2": {
        "data": "data/okan_dataset_islemsel_v2.xlsx",
        "syndecan": (1,),
        "feature_modes": (0,),
        "permute_outcome": False,
    },
    # Negative control: main data with the outcome randomly permuted.
    "karistirilmis_v2": {
        "data": "data/okan_dataset_ana_v2.xlsx",
        "syndecan": (1,),
        "feature_modes": (0,),
        "permute_outcome": True,
    },
}

TARGET_COLUMN = "hypotension"

# Biomarker that is kept in the "with_syndecan_1" arm and dropped in the
# "without_syndecan_1" arm. The column must be present in the data.
SYNDECAN_COLUMN = "syndecan_1"


def git_commit():
    """Current commit, with '+dirty' if the working tree has changes."""
    try:
        def git(*args):
            return subprocess.run(
                ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
            ).stdout.strip()

        return git("rev-parse", "HEAD") + ("+dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


class TorchMLP(nn.Module):
    """Feed-forward MLP (Linear -> BatchNorm -> ReLU -> Dropout blocks) for binary classification."""

    def __init__(self, input_dim, hidden_sizes, dropout):
        super().__init__()
        layers = []
        prev_dim = input_dim

        for h in hidden_sizes:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h

        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(1)


class HypotensionClassifier:
    """
    Post-spinal hypotension prediction pipeline for one experiment.

    - One stratified 5-fold outer split of the observed outcome (seed 42),
      identical for every model, feature mode, predictor set and data file;
      it is written to folds.csv and checked on every call.
    - Within each training fold, stratified inner 5-fold cross-validation
      is used for the Optuna search (and early stopping). The best
      configuration is refitted on the whole training fold; the validation
      fold is used only to evaluate it.
    - Out-of-fold probabilities are saved; `aggregate` pools them per
      configuration.

    Models:
        0: LogisticRegression
        1: RandomForest
        2: XGBoost
        3: GradientBoosting
        4: SVM
        5: NeuralNetwork
        6: LightGBM
        7: CatBoost
        8: ExtraTrees

    feature_mode:
        0: no feature reduction
        1: PCA
        2: SelectKBest(f_classif)
        3: SelectKBest(mutual_info)
    """

    MODELS_CONFIG = {
        0: {"name": "LogisticRegression", "use_scaler": True, "scaler_type": "standard", "gpu": False},
        1: {"name": "RandomForest", "use_scaler": False, "scaler_type": "standard", "gpu": False},
        2: {"name": "XGBoost", "use_scaler": False, "scaler_type": "standard", "gpu": False},
        3: {"name": "GradientBoosting", "use_scaler": False, "scaler_type": "standard", "gpu": False},
        4: {"name": "SVM", "use_scaler": True, "scaler_type": "standard", "gpu": False},
        5: {"name": "NeuralNetwork", "use_scaler": True, "scaler_type": "standard", "gpu": True},
        6: {"name": "LightGBM", "use_scaler": False, "scaler_type": "standard", "gpu": False},
        7: {"name": "CatBoost", "use_scaler": False, "scaler_type": "standard", "gpu": False},
        8: {"name": "ExtraTrees", "use_scaler": False, "scaler_type": "standard", "gpu": False},
    }

    FEATURE_MODES = {
        0: "nofeat",
        1: "pca",
        2: "fs_fclassif",
        3: "fs_mutual_info",
    }

    FEATURE_DIMS = [5, 10, 20, 50]

    # Optuna trials: the same budget for every algorithm.
    N_TRIALS = {
        name: 100
        for name in (
            "LogisticRegression", "RandomForest", "XGBoost", "GradientBoosting", "SVM",
            "NeuralNetwork", "LightGBM", "CatBoost", "ExtraTrees",
        )
    }

    # Stratified inner folds within each training fold for the Optuna search.
    N_INNER_FOLDS = 5

    # Off: the event rate is 56.8%, and weighting shifts the predicted
    # probabilities and so degrades calibration.
    USE_CLASS_WEIGHT = False

    def __init__(self, experiment):
        if experiment not in EXPERIMENTS:
            raise ValueError(f"Unknown experiment '{experiment}'. Valid: {list(EXPERIMENTS)}")
        self.experiment = experiment
        self.config = EXPERIMENTS[experiment]
        self.data_file = os.path.join(PROJECT_ROOT, self.config["data"])
        self.base_path = os.path.join(RESULTS_ROOT, experiment)
        self.with_syndecan_path = os.path.join(self.base_path, "with_syndecan_1")
        self.without_syndecan_path = os.path.join(self.base_path, "without_syndecan_1")

        self.n_folds = N_OUTER_FOLDS
        self.random_state = RANDOM_STATE
        self.git_commit = git_commit()
        self._data = None

    def _class_weight(self):
        return "balanced" if self.USE_CLASS_WEIGHT else None

    def _pos_weight(self, y):
        n_pos = float((y == 1).sum())
        n_neg = float((y == 0).sum())
        return n_neg / n_pos if (self.USE_CLASS_WEIGHT and n_pos > 0) else 1.0

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    @staticmethod
    def get_model_info(model_id=None):
        if model_id is None:
            return HypotensionClassifier.MODELS_CONFIG
        if model_id not in HypotensionClassifier.MODELS_CONFIG:
            raise ValueError(
                f"Invalid model_id: {model_id}. "
                f"Valid IDs: {list(HypotensionClassifier.MODELS_CONFIG.keys())}"
            )
        return HypotensionClassifier.MODELS_CONFIG[model_id]

    @staticmethod
    def _write_atomic(path, write):
        """Write via a private temporary file, so parallel runs never read a partial file."""
        tmp = f"{path}.{os.getpid()}.tmp"
        write(tmp)
        os.replace(tmp, path)

    def check_manifest(self):
        """
        Write run_manifest.json once per experiment (data checksum, seeds and
        software); refuse to add results from a different data file.
        """
        with open(self.data_file, "rb") as f:
            data_sha256 = hashlib.sha256(f.read()).hexdigest()

        path = os.path.join(self.base_path, "run_manifest.json")
        if os.path.exists(path):
            with open(path) as f:
                recorded = json.load(f)["data_sha256"]
            if recorded != data_sha256:
                raise RuntimeError(
                    f"{self.data_file} (sha256 {data_sha256[:12]}) differs from the data this "
                    f"experiment was started with (sha256 {recorded[:12]}). Use a new results folder."
                )
            return

        manifest = {
            "experiment": self.experiment,
            "data_file": self.config["data"],
            "data_sha256": data_sha256,
            "permute_outcome": self.config["permute_outcome"],
            "n_outer_folds": self.n_folds,
            "n_inner_folds": self.N_INNER_FOLDS,
            "random_state": self.random_state,
            "use_class_weight": self.USE_CLASS_WEIGHT,
            "n_trials": self.N_TRIALS,
            "created": datetime.now().isoformat(timespec="seconds"),
            "git_commit": self.git_commit,
            "python": sys.version.split()[0],
            "packages": {
                m.__name__: m.__version__
                for m in (np, pd, sklearn, xgboost, lightgbm, catboost, optuna, torch)
            },
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        }
        os.makedirs(self.base_path, exist_ok=True)

        def write(tmp):
            with open(tmp, "w") as f:
                json.dump(manifest, f, indent=4)

        self._write_atomic(path, write)

    def make_folds(self, y):
        """
        Stratified outer folds of the outcome (seed 42). They depend only on
        the outcome and the row order, so the experiments on the real outcome
        all get the same folds. Returns {fold: (train_idx, val_idx)}.
        """
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        folds = {}
        fold_of_row = np.zeros(len(y), dtype=int)
        for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros((len(y), 1)), y), 1):
            folds[fold] = (train_idx, val_idx)
            fold_of_row[val_idx] = fold

        # satir_no is the 1-based row number in the data file.
        table = pd.DataFrame({"satir_no": np.arange(1, len(y) + 1), "fold": fold_of_row})
        path = os.path.join(self.base_path, "folds.csv")
        if os.path.exists(path):
            saved = pd.read_csv(path)
            if list(saved.columns) != list(table.columns) or not np.array_equal(saved.values, table.values):
                raise RuntimeError(f"Outer folds differ from {path}.")
        else:
            self._write_atomic(path, lambda tmp: table.to_csv(tmp, index=False))
        return folds

    def load_data(self):
        """
        Predictors, outcome and outer folds. The negative control permutes
        the outcome first and stratifies its folds on the permuted outcome,
        exactly as the real analysis does on the real one; folds stratified
        on the real outcome would leave the permuted events unbalanced across
        folds and bias the pooled AUROC below 0.5.
        """
        if self._data is None:
            self.check_manifest()
            X, y = self.read_data(self.data_file)
            if self.config["permute_outcome"]:
                rng = np.random.default_rng(self.random_state)
                y = pd.Series(rng.permutation(y.values), index=y.index)
            folds = self.make_folds(y)
            self._data = (X, y, folds)
        return self._data

    def save_predictions(self, predictions, y_true, val_idx, model_name, fold, include_syndecan, feature_mode, feat_dim):
        """Save out-of-fold probabilities as .npy, with the 1-based row numbers."""
        save_path = self.with_syndecan_path if include_syndecan else self.without_syndecan_path

        mode_label = self.FEATURE_MODES[feature_mode]
        dim_label = "full" if feat_dim is None else str(feat_dim)

        pred_file = os.path.join(
            save_path,
            "predictions",
            f"{model_name}_{mode_label}_dim{dim_label}_fold{fold}_pred.npy",
        )

        pred_data = {
            "satir_no": np.asarray(val_idx) + 1,
            "y_true": y_true,
            "y_pred_proba": predictions["proba"],
            "model_name": model_name,
            "fold": fold,
            "feature_mode": feature_mode,
            "feat_dim": feat_dim,
            "include_syndecan": include_syndecan,
        }

        np.save(pred_file, pred_data)
        return pred_file

    def read_data(self, file_path):
        df = pd.read_excel(file_path, engine="openpyxl")
        df.columns = [str(c).strip() for c in df.columns]

        target = TARGET_COLUMN
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in {file_path}.")

        # No patient is dropped: a missing outcome stops the run (row numbers
        # must stay the row numbers of the file).
        y = pd.to_numeric(df[target], errors="coerce")
        if y.isna().any() or not set(y.unique()) <= {0, 1}:
            raise ValueError(f"Target column '{target}' must be coded 0 (no hypotension) / 1 (hypotension).")
        y = y.astype(int)
        X = df.drop([target], axis=1)
        X = X.apply(pd.to_numeric, errors="coerce")

        return X, y

    def get_scalers(self):
        return {
            "standard": StandardScaler(),
            "robust": RobustScaler(),
            "minmax": MinMaxScaler(),
        }

    def get_imputer(self):
        return SimpleImputer(strategy="median")

    def preprocess_data(
        self,
        X_train,
        y_train,
        X_val,
        feature_mode=0,
        feat_dim=None,
        use_scaler=False,
        scaler_type="standard",
    ):
        """
        Fit median imputation, feature reduction and scaling on X_train only,
        and apply the fitted transformers to X_train and X_val.
        """
        imputer = self.get_imputer()
        X_train_imp = imputer.fit_transform(X_train)

        pca = None
        selector = None

        if feature_mode == 1:  # PCA
            if feat_dim is None:
                raise ValueError("feat_dim must be set for PCA.")
            n_components = min(feat_dim, X_train_imp.shape[1])
            pca = PCA(n_components=n_components, random_state=self.random_state)
            X_train_feat = pca.fit_transform(X_train_imp)

        elif feature_mode == 2:  # SelectKBest f_classif
            if feat_dim is None:
                raise ValueError("feat_dim must be set for FS.")
            k = min(feat_dim, X_train_imp.shape[1])
            selector = SelectKBest(score_func=f_classif, k=k)
            X_train_feat = selector.fit_transform(X_train_imp, y_train)

        elif feature_mode == 3:  # SelectKBest mutual_info
            if feat_dim is None:
                raise ValueError("feat_dim must be set for FS.")
            k = min(feat_dim, X_train_imp.shape[1])
            # mutual_info_classif is stochastic; fix its seed for reproducibility.
            score_func = partial(mutual_info_classif, random_state=self.random_state)
            selector = SelectKBest(score_func=score_func, k=k)
            X_train_feat = selector.fit_transform(X_train_imp, y_train)

        else:  # No feature reduction
            X_train_feat = X_train_imp

        scaler = None
        if use_scaler:
            scaler = self.get_scalers()[scaler_type]
            X_train_proc = scaler.fit_transform(X_train_feat)
        else:
            X_train_proc = X_train_feat

        X_val_proc = self.apply_preprocessing(X_val, imputer, scaler, pca, selector)

        return X_train_proc, X_val_proc, imputer, scaler, pca, selector

    @staticmethod
    def apply_preprocessing(X, imputer, scaler, pca, selector):
        """Apply already-fitted preprocessing transformers to new data."""
        X_proc = imputer.transform(X)
        if pca is not None:
            X_proc = pca.transform(X_proc)
        if selector is not None:
            X_proc = selector.transform(X_proc)
        if scaler is not None:
            X_proc = scaler.transform(X_proc)
        return X_proc

    # ==================== NEURAL NETWORK ====================
    def _build_torch_model_from_trial(self, input_dim, trial):
        n_layers = trial.suggest_int("n_layers", 1, 3)
        hidden_sizes = []
        for i in range(n_layers):
            h = trial.suggest_int(f"hidden_size_l{i}", 16, 128, step=16)
            hidden_sizes.append(h)
        dropout = trial.suggest_float("dropout", 0.1, 0.5)

        model = TorchMLP(input_dim=input_dim, hidden_sizes=hidden_sizes, dropout=dropout)
        return model, hidden_sizes, dropout

    def _train_torch_model(
        self,
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        lr,
        batch_size,
        weight_decay,
        max_epochs=200,
        patience=20,
        device=None,
    ):
        """
        Train with AdamW and a pos_weight-ed BCE loss.

        With a validation set: ReduceLROnPlateau and early stopping on
        validation AUROC; the model is restored to its best epoch.
        Without one (X_val is None): exactly max_epochs epochs at a constant
        learning rate.

        Returns (best validation AUROC or NaN, model, number of epochs the
        returned model was trained for).
        """
        if device is None:
            # CPU only: GPU kernels are not bit-for-bit reproducible.
            device = torch.device("cpu")

        model = model.to(device)

        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        y_train_t = torch.tensor(y_train, dtype=torch.float32)
        train_ds = TensorDataset(X_train_t, y_train_t)

        # BatchNorm cannot be trained on a single sample, so drop a trailing
        # training batch of size one.
        drop_last = len(train_ds) % batch_size == 1
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=drop_last)

        has_val = X_val is not None
        if has_val:
            X_val_t = torch.tensor(X_val, dtype=torch.float32)
            y_val_t = torch.tensor(y_val, dtype=torch.float32)
            val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False)

        pos_weight = torch.tensor([self._pos_weight(y_train)]).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        if has_val:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="max",
                factor=0.5,
                patience=5,
            )

        best_val_auc = 0.5
        best_state = None
        best_epoch = 0
        epochs_no_improve = 0
        epochs_run = 0

        for epoch in range(max_epochs):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            epochs_run = epoch + 1

            if not has_val:
                continue

            # Validation
            model.eval()
            all_logits = []
            all_y = []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(device)
                    logits = model(xb)
                    all_logits.append(logits.cpu().numpy())
                    all_y.append(yb.numpy())

            all_logits = np.concatenate(all_logits)
            all_y = np.concatenate(all_y)
            y_proba = 1.0 / (1.0 + np.exp(-all_logits))

            if len(np.unique(all_y)) < 2:
                val_auc = 0.5
            else:
                try:
                    val_auc = roc_auc_score(all_y, y_proba)
                except ValueError:
                    val_auc = 0.5

            scheduler.step(val_auc)

            if val_auc > best_val_auc + 1e-5:
                best_val_auc = val_auc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epochs_run
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience:
                break

        if not has_val:
            return float("nan"), model, epochs_run

        if best_state is not None:
            model.load_state_dict(best_state)
            return best_val_auc, model, best_epoch

        # Validation AUROC never rose above 0.5: the final model is returned.
        return best_val_auc, model, epochs_run

    # ==================== SEARCH SPACES ====================
    # Sized for about 240 patients per inner training set: shallow trees,
    # learning rates of 0.01-0.3 and explicit regularisation. Suggested names
    # are the estimator's own argument names, so the refit is simply
    # {**best_params, **fixed_params}.
    N_TREES = 500  # random forest and extra trees (not tuned)
    MAX_BOOSTING_ROUNDS = 1000  # XGBoost, LightGBM, CatBoost: early stopping decides
    EARLY_STOPPING_ROUNDS = 50

    ESTIMATORS = {
        "LogisticRegression": LogisticRegression,
        "RandomForest": RandomForestClassifier,
        "XGBoost": XGBClassifier,
        "GradientBoosting": GradientBoostingClassifier,
        "SVM": SVC,
        "LightGBM": LGBMClassifier,
        "CatBoost": CatBoostClassifier,
        "ExtraTrees": ExtraTreesClassifier,
    }

    def suggest_params(self, model_name, trial):
        """Tuned hyperparameters of one Optuna trial (all except the neural network)."""
        s = trial
        if model_name == "LogisticRegression":
            p = {
                "C": s.suggest_float("C", 1e-4, 1e2, log=True),
                "penalty": s.suggest_categorical("penalty", ["l1", "l2", "elasticnet"]),
            }
            if p["penalty"] == "elasticnet":
                p["l1_ratio"] = s.suggest_float("l1_ratio", 0.0, 1.0)
            return p

        if model_name in ("RandomForest", "ExtraTrees"):
            p = {
                "max_depth": s.suggest_int("max_depth", 2, 16),
                "min_samples_leaf": s.suggest_int("min_samples_leaf", 1, 20),
                "max_features": s.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5]),
            }
            if model_name == "RandomForest":
                p["max_samples"] = s.suggest_float("max_samples", 0.5, 1.0)
            return p

        if model_name == "XGBoost":
            return {
                "max_depth": s.suggest_int("max_depth", 2, 6),
                "learning_rate": s.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": s.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": s.suggest_float("colsample_bytree", 0.3, 1.0),
                "min_child_weight": s.suggest_int("min_child_weight", 1, 10),
                "gamma": s.suggest_float("gamma", 0.0, 5.0),
                "reg_alpha": s.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "reg_lambda": s.suggest_float("reg_lambda", 1e-3, 10, log=True),
            }

        if model_name == "GradientBoosting":
            return {
                "n_estimators": s.suggest_int("n_estimators", 50, 1000, step=50),
                "learning_rate": s.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": s.suggest_int("max_depth", 2, 6),
                "subsample": s.suggest_float("subsample", 0.5, 1.0),
                "min_samples_leaf": s.suggest_int("min_samples_leaf", 1, 20),
                "max_features": s.suggest_categorical("max_features", ["sqrt", 0.3, 0.5, None]),
            }

        if model_name == "SVM":
            p = {
                "kernel": s.suggest_categorical("kernel", ["rbf", "linear"]),
                "C": s.suggest_float("C", 1e-3, 1e2, log=True),
            }
            if p["kernel"] == "rbf":
                p["gamma"] = s.suggest_float("gamma", 1e-4, 1.0, log=True)
            return p

        if model_name == "LightGBM":
            return {
                "learning_rate": s.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": s.suggest_int("num_leaves", 4, 32),
                "max_depth": s.suggest_int("max_depth", 2, 6),
                "min_child_samples": s.suggest_int("min_child_samples", 5, 40),
                "subsample": s.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": s.suggest_float("colsample_bytree", 0.3, 1.0),
                "reg_alpha": s.suggest_float("reg_alpha", 1e-3, 10, log=True),
                "reg_lambda": s.suggest_float("reg_lambda", 1e-3, 10, log=True),
            }

        if model_name == "CatBoost":
            return {
                "depth": s.suggest_int("depth", 2, 8),
                "learning_rate": s.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "l2_leaf_reg": s.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
                "random_strength": s.suggest_float("random_strength", 0.0, 5.0),
                "bagging_temperature": s.suggest_float("bagging_temperature", 0.0, 1.0),
            }

        raise ValueError(f"Unknown model: {model_name}")

    def fixed_params(self, model_name, y):
        """Arguments that are not tuned (seed, class weighting, tree counts, ...)."""
        rs, cw, pw = self.random_state, self._class_weight(), self._pos_weight(y)
        return {
            "LogisticRegression": {"solver": "saga", "max_iter": 5000, "tol": 1e-5, "random_state": rs, "class_weight": cw},
            "RandomForest": {"n_estimators": self.N_TREES, "bootstrap": True, "random_state": rs, "class_weight": cw, "n_jobs": -1},
            "ExtraTrees": {"n_estimators": self.N_TREES, "bootstrap": False, "random_state": rs, "class_weight": cw, "n_jobs": -1},
            "XGBoost": {
                "n_estimators": self.MAX_BOOSTING_ROUNDS, "eval_metric": "logloss", "tree_method": "hist",
                "use_label_encoder": False, "random_state": rs, "scale_pos_weight": pw,
            },
            "GradientBoosting": {"random_state": rs},
            "SVM": {"probability": True, "random_state": rs, "class_weight": cw},
            "LightGBM": {
                # subsample_freq=1: LightGBM ignores subsample unless bagging is on.
                # deterministic: the same result whatever the number of CPU threads.
                "n_estimators": self.MAX_BOOSTING_ROUNDS, "subsample_freq": 1, "random_state": rs,
                "verbose": -1, "deterministic": True, "force_row_wise": True, "scale_pos_weight": pw,
            },
            "CatBoost": {
                "iterations": self.MAX_BOOSTING_ROUNDS, "random_state": rs, "verbose": False,
                "allow_writing_files": False, "scale_pos_weight": pw,
            },
        }[model_name]

    # ==================== OPTUNA OBJECTIVES ====================
    # Each objective fits on one (inner training, inner validation) pair and
    # returns the validation AUROC; train_single_model averages it over the
    # inner folds. Early-stopping models also record, per inner fold, the
    # number of boosting rounds / epochs at which they stopped.
    @staticmethod
    def _record_stopping_point(trial, n_used):
        stops = trial.user_attrs.get("stopping_points", [])
        trial.set_user_attr("stopping_points", stops + [int(n_used)])

    def objective(self, model_name, trial, X_train, y_train, X_val, y_val, feature_mode, feat_dim, use_scaler, scaler_type):
        if model_name == "NeuralNetwork":
            return self.objective_nn(trial, X_train, y_train, X_val, y_val, feature_mode, feat_dim, use_scaler, scaler_type)

        X_train_proc, X_val_proc, _, _, _, _ = self.preprocess_data(
            X_train,
            y_train,
            X_val,
            feature_mode=feature_mode,
            feat_dim=feat_dim,
            use_scaler=use_scaler,
            scaler_type=scaler_type,
        )

        params = {**self.suggest_params(model_name, trial), **self.fixed_params(model_name, y_train)}
        model = self.ESTIMATORS[model_name](**params)
        es = self.EARLY_STOPPING_ROUNDS

        if model_name == "XGBoost":
            model.fit(X_train_proc, y_train, eval_set=[(X_val_proc, y_val)], early_stopping_rounds=es, verbose=False)
            self._record_stopping_point(trial, model.best_iteration + 1)
        elif model_name == "LightGBM":
            model.fit(
                X_train_proc,
                y_train,
                eval_set=[(X_val_proc, y_val)],
                eval_metric="binary_logloss",
                callbacks=[lightgbm.early_stopping(es, verbose=False)],
            )
            self._record_stopping_point(trial, max(1, model.best_iteration_))
        elif model_name == "CatBoost":
            model.fit(X_train_proc, y_train, eval_set=(X_val_proc, y_val), early_stopping_rounds=es, verbose=False)
            self._record_stopping_point(trial, model.get_best_iteration() + 1)
        else:
            model.fit(X_train_proc, y_train)

        if len(np.unique(y_val)) < 2:
            return 0.5
        return roc_auc_score(y_val, model.predict_proba(X_val_proc)[:, 1])

    def objective_nn(self, trial, X_train, y_train, X_val, y_val, feature_mode, feat_dim, use_scaler, scaler_type):
        X_train_proc, X_val_proc, _, _, _, _ = self.preprocess_data(
            X_train,
            y_train,
            X_val,
            feature_mode=feature_mode,
            feat_dim=feat_dim,
            use_scaler=use_scaler,
            scaler_type=scaler_type,
        )

        input_dim = X_train_proc.shape[1]
        # Seed weight initialisation and mini-batch shuffling.
        torch.manual_seed(self.random_state)
        model, _, _ = self._build_torch_model_from_trial(input_dim, trial)

        lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
        batch_size = trial.suggest_int("batch_size", 16, 64, step=16)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)

        best_auc, _, n_epochs = self._train_torch_model(
            model,
            X_train_proc,
            y_train,
            X_val_proc,
            y_val,
            lr=lr,
            batch_size=batch_size,
            weight_decay=weight_decay,
            max_epochs=200,
            patience=20,
        )
        self._record_stopping_point(trial, n_epochs)

        return best_auc

    # ==================== METRICS ====================
    def calculate_metrics(self, y_true, y_pred_proba):
        """
        Discrimination (AUROC, AUPRC) and overall accuracy (Brier score) on
        one validation fold. AUPRC is computed as average precision.
        """
        y_true = np.asarray(y_true).astype(int)
        y_pred_proba = np.asarray(y_pred_proba, dtype=float)
        both_classes = len(np.unique(y_true)) == 2

        return {
            "auroc": float(roc_auc_score(y_true, y_pred_proba)) if both_classes else float("nan"),
            "auprc": float(average_precision_score(y_true, y_pred_proba)) if both_classes else float("nan"),
            "brier": float(brier_score_loss(y_true, y_pred_proba)),
            "n": int(len(y_true)),
            "n_events": int(y_true.sum()),
        }

    # ==================== SINGLE MODEL TRAINING ====================
    def train_single_model(
        self,
        model_name,
        X_train,
        y_train,
        X_val,
        y_val,
        use_scaler=False,
        scaler_type="standard",
        feature_mode=0,
        feat_dim=None,
    ):
        """
        Tune, refit and evaluate one model on one cross-validation fold.

        X_train / y_train is the training fold and X_val / y_val the
        validation fold. Each Optuna trial is scored by the mean AUROC over
        stratified inner folds of the training fold; preprocessing and early
        stopping happen inside each inner fold. The best configuration is then
        refitted on the whole training fold, and the validation fold is used
        for nothing but the final evaluation.
        """
        print(f"  Training {model_name} | feature_mode={feature_mode}, feat_dim={feat_dim}")

        if model_name not in self.N_TRIALS:
            raise ValueError(f"Unknown model: {model_name}")

        # Inner folds of the training fold. They depend only on y_train and
        # the seed, so they are identical for every model, feature mode and
        # predictor set.
        inner_cv = StratifiedKFold(
            n_splits=self.N_INNER_FOLDS,
            shuffle=True,
            random_state=self.random_state,
        )
        inner_folds = list(inner_cv.split(np.zeros((len(y_train), 1)), y_train))

        study = optuna.create_study(
            direction="maximize",
            sampler=TPESampler(seed=self.random_state),
        )

        objective = partial(self.objective, model_name)

        def cv_objective(trial):
            # Within one trial, every inner fold receives the same
            # hyperparameters (Optuna returns the already-suggested values).
            aurocs = [
                objective(
                    trial,
                    X_train[tr],
                    y_train[tr],
                    X_train[va],
                    y_train[va],
                    feature_mode,
                    feat_dim,
                    use_scaler,
                    scaler_type,
                )
                for tr, va in inner_folds
            ]
            return float(np.mean(aurocs))

        study.optimize(
            cv_objective,
            n_trials=self.N_TRIALS[model_name],
            show_progress_bar=False,
        )

        best_params = study.best_params

        # Early-stopping models (XGBoost, LightGBM, CatBoost, neural network): the refit
        # uses the mean stopping point of the best trial over the inner folds
        # as its number of boosting rounds / epochs.
        stopping_points = study.best_trial.user_attrs.get("stopping_points")
        refit_iterations = max(1, int(round(np.mean(stopping_points)))) if stopping_points else None

        # Refit preprocessing and model on the whole training fold; the fitted
        # preprocessing is then applied to the validation fold.
        X_fit_proc, X_val_proc, imputer, scaler, pca, selector = self.preprocess_data(
            X_train,
            y_train,
            X_val,
            feature_mode=feature_mode,
            feat_dim=feat_dim,
            use_scaler=use_scaler,
            scaler_type=scaler_type,
        )
        y_fit = y_train

        # Train final model with best params
        if model_name == "NeuralNetwork":
            input_dim = X_fit_proc.shape[1]
            n_layers = best_params["n_layers"]
            hidden_sizes = [best_params[f"hidden_size_l{i}"] for i in range(n_layers)]

            torch.manual_seed(self.random_state)
            model = TorchMLP(
                input_dim=input_dim,
                hidden_sizes=hidden_sizes,
                dropout=best_params["dropout"],
            )

            # No validation data: fixed number of epochs, constant learning rate.
            _, model, _ = self._train_torch_model(
                model,
                X_fit_proc,
                y_fit,
                None,
                None,
                lr=best_params["lr"],
                batch_size=best_params["batch_size"],
                weight_decay=best_params["weight_decay"],
                max_epochs=refit_iterations,
            )

            model.eval()
            device = next(model.parameters()).device
            with torch.no_grad():
                X_val_t = torch.tensor(X_val_proc, dtype=torch.float32).to(device)
                logits = model(X_val_t).cpu().numpy()

            y_pred_proba = 1.0 / (1.0 + np.exp(-logits))

        else:
            params = {**best_params, **self.fixed_params(model_name, y_fit)}
            # Early-stopping models: as many rounds as the mean inner stopping point.
            if model_name in ("XGBoost", "LightGBM"):
                params["n_estimators"] = refit_iterations
            elif model_name == "CatBoost":
                params["iterations"] = refit_iterations

            model = self.ESTIMATORS[model_name](**params)
            model.fit(X_fit_proc, y_fit)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        # The validation fold is used here, and only here.
        metrics = self.calculate_metrics(y_val, y_pred_proba)

        return {
            "model": model,
            "imputer": imputer,
            "scaler": scaler,
            "pca": pca,
            "selector": selector,
            "best_params": best_params,
            "best_inner_auroc": float(study.best_value),
            "refit_iterations": refit_iterations,
            "metrics": metrics,
            "feature_mode": feature_mode,
            "feat_dim": feat_dim,
            "predictions": {
                "proba": y_pred_proba,
            },
        }

    # ==================== ONE CALL ====================
    def run_call(self, model_id, include_syndecan, fold, feature_mode):
        """
        One (model, predictor set, outer fold, feature mode); feature modes
        1-3 run every k in FEATURE_DIMS. A configuration whose results JSON
        exists is skipped, so an interrupted run can simply be restarted.
        Saves the fitted model, the metrics and best hyperparameters (JSON)
        and the out-of-fold probabilities (.npy).
        """
        if not 1 <= fold <= self.n_folds:
            raise ValueError(f"fold must be in [1, {self.n_folds}], got {fold}")
        if feature_mode not in self.FEATURE_MODES:
            raise ValueError(f"feature_mode must be in {list(self.FEATURE_MODES)}, got {feature_mode}")

        model_config = self.get_model_info(model_id)
        model_name = model_config["name"]
        mode_label = self.FEATURE_MODES[feature_mode]

        X, y, folds = self.load_data()

        # Without this column the two arms would be identical and the
        # syndecan-1 ablation meaningless, so fail loudly.
        if SYNDECAN_COLUMN not in X.columns:
            raise ValueError(f"Column '{SYNDECAN_COLUMN}' not found in {self.data_file}.")

        if include_syndecan:
            X_data = X
            save_path = self.with_syndecan_path
            synd_label = "with_syndecan_1"
        else:
            X_data = X.drop([SYNDECAN_COLUMN], axis=1)
            save_path = self.without_syndecan_path
            synd_label = "without_syndecan_1"

        for sub in ("fold_results", "fold_models", "predictions"):
            os.makedirs(os.path.join(save_path, sub), exist_ok=True)

        train_idx, val_idx = folds[fold]
        X_train_raw = X_data.iloc[train_idx].values
        X_val_raw = X_data.iloc[val_idx].values
        y_train = y.iloc[train_idx].values
        y_val = y.iloc[val_idx].values

        dims_list = [None] if feature_mode == 0 else self.FEATURE_DIMS

        for feat_dim in dims_list:
            dim_label = "full" if feat_dim is None else str(feat_dim)
            exp_name = f"{synd_label}_{model_name}_{mode_label}_dim{dim_label}_fold{fold}"
            results_path = os.path.join(save_path, "fold_results", f"{exp_name}_results.json")
            if os.path.exists(results_path):
                print(f"Already done, skipping: {self.experiment}/{exp_name}")
                continue

            print(f"\n>>> {self.experiment}: {exp_name}")
            start = time.time()
            result = self.train_single_model(
                model_name,
                X_train_raw,
                y_train,
                X_val_raw,
                y_val,
                use_scaler=model_config.get("use_scaler", False),
                scaler_type=model_config.get("scaler_type", "standard"),
                feature_mode=feature_mode,
                feat_dim=feat_dim,
            )
            elapsed = time.time() - start

            metrics = result["metrics"]
            record = {
                **metrics,
                "experiment": self.experiment,
                "model_name": model_name,
                "model_id": model_id,
                "include_syndecan": int(include_syndecan),
                "feature_mode": feature_mode,
                "feature_mode_label": mode_label,
                "feat_dim": -1 if feat_dim is None else int(feat_dim),
                "dim_label": dim_label,
                "fold": fold,
                "best_inner_auroc": result["best_inner_auroc"],
                "refit_iterations": result["refit_iterations"],
                "best_params": result["best_params"],
                "elapsed_sec": round(elapsed, 1),
                "git_commit": self.git_commit,
            }

            with open(os.path.join(save_path, "fold_models", f"{exp_name}_model.pkl"), "wb") as f:
                pickle.dump(
                    {
                        "model": result["model"],
                        "imputer": result["imputer"],
                        "scaler": result["scaler"],
                        "pca": result["pca"],
                        "selector": result["selector"],
                        "best_params": result["best_params"],
                        "feature_mode": feature_mode,
                        "feat_dim": feat_dim,
                        "fold": fold,
                    },
                    f,
                )

            self.save_predictions(
                result["predictions"], y_val, val_idx, model_name, fold, include_syndecan, feature_mode, feat_dim
            )

            # Written last: the results JSON marks the configuration as done.
            def write(tmp):
                with open(tmp, "w") as f:
                    json.dump(record, f, indent=4)

            self._write_atomic(results_path, write)

            print(
                f"    AUROC={metrics['auroc']:.4f}, AUPRC={metrics['auprc']:.4f}, "
                f"Brier={metrics['brier']:.4f} ({elapsed / 60:.1f} min)"
            )

    def run_all(self, model_ids=None, feature_modes=None):
        """Every call of the experiment, the primary feature mode 0 first."""
        model_ids = list(self.MODELS_CONFIG) if model_ids is None else model_ids
        feature_modes = self.config["feature_modes"] if feature_modes is None else feature_modes
        for feature_mode in sorted(feature_modes):
            if feature_mode not in self.config["feature_modes"]:
                raise ValueError(f"Feature mode {feature_mode} is not part of {self.experiment}.")
            for model_id in model_ids:
                for include_syndecan in self.config["syndecan"]:
                    for fold in range(1, self.n_folds + 1):
                        self.run_call(model_id, bool(include_syndecan), fold, feature_mode)

    # ==================== AGGREGATION ====================
    def collect_predictions(self):
        """
        One row per patient, model, predictor set, feature mode and k: the
        out-of-fold prediction. Checks that every prediction sits in its
        fold of folds.csv.
        """
        rows = []
        for path in (self.with_syndecan_path, self.without_syndecan_path):
            for f in sorted(glob.glob(os.path.join(path, "predictions", "*_pred.npy"))):
                p = np.load(f, allow_pickle=True).item()
                rows.append(
                    pd.DataFrame(
                        {
                            "satir_no": p["satir_no"],
                            "fold": p["fold"],
                            "model": p["model_name"],
                            "syndecan": int(p["include_syndecan"]),
                            "feature_mode": p["feature_mode"],
                            "feat_dim": -1 if p["feat_dim"] is None else p["feat_dim"],
                            "y_true": np.asarray(p["y_true"]).astype(int),
                            "y_pred": np.asarray(p["y_pred_proba"], dtype=float),
                        }
                    )
                )
        if not rows:
            return None

        long = pd.concat(rows, ignore_index=True)
        folds = self.read_folds().set_index("satir_no")["fold"]
        if not (long["fold"].values == folds.loc[long["satir_no"]].values).all():
            raise RuntimeError(f"Predictions in {self.base_path} do not match folds.csv.")
        return long.sort_values(CONFIG_KEYS + ["satir_no"]).reset_index(drop=True)

    def read_folds(self):
        return pd.read_csv(os.path.join(self.base_path, "folds.csv"))

    def aggregate(self):
        """
        Write predictions.csv (every out-of-fold prediction), summary.csv
        (one row per configuration), calibration_curve.csv, net_benefit.csv
        and, when both predictor sets were run, syndecan_delta.csv (paired
        AUROC and AUPRC differences, with minus without).
        """
        long = self.collect_predictions()
        if long is None:
            print(f"No predictions found in {self.base_path}.")
            return None
        n_patients = len(self.read_folds())

        commits = {
            json.load(open(f))["git_commit"]
            for f in glob.glob(os.path.join(self.base_path, "*", "fold_results", "*_results.json"))
        }
        if len(commits) > 1:
            print(f"WARNING: results come from more than one code version: {sorted(commits)}")

        outputs = {
            "predictions.csv": long,
            "summary.csv": summarise(long, n_patients),
            "calibration_curve.csv": calibration_table(long, n_patients),
            "net_benefit.csv": net_benefit(long, n_patients),
        }
        if set(long["syndecan"]) == {0, 1}:
            outputs["syndecan_delta.csv"] = paired_delta(
                long[long.syndecan == 0], long[long.syndecan == 1],
                ["model", "feature_mode", "feat_dim"], n_patients, "without", "with",
            )
        for name, table in outputs.items():
            table.to_csv(os.path.join(self.base_path, name), index=False)
            print(f"Saved {os.path.join(self.base_path, name)}")
        return outputs["summary.csv"]


# ==================== METRICS OVER POOLED PREDICTIONS ====================
CONFIG_KEYS = ["model", "syndecan", "feature_mode", "feat_dim"]

# Risk thresholds for decision curve analysis.
NET_BENEFIT_THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def auroc(y, p):
    """AUROC as the Mann-Whitney statistic (ties count one half); equals roc_auc_score."""
    ranks = rankdata(p)
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def auprc(y, p):
    """AUPRC as average precision; equals average_precision_score."""
    order = np.argsort(-p, kind="mergesort")
    y, p = y[order], p[order]
    last_of_tie = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    tp = np.cumsum(y)[last_of_tie]
    precision = tp / (last_of_tie + 1)
    recall = tp / tp[-1]
    return np.sum(np.diff(np.r_[0, recall]) * precision)


def bootstrap_indices(n):
    """The same N_BOOTSTRAP resamples of patients (seed 42) for every configuration."""
    rng = np.random.default_rng(RANDOM_STATE)
    return [rng.integers(0, n, n) for _ in range(N_BOOTSTRAP)]


def _ci(values):
    return np.percentile(values, 2.5), np.percentile(values, 97.5)


def _logit_fit(X, y, offset=None):
    """Maximum-likelihood logistic regression by Newton-Raphson."""
    off = np.zeros(len(y)) if offset is None else offset
    b = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-(X @ b + off)))
        step = np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]), X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return b


def _complete_configs(long, n_patients):
    """(key, y, p) per configuration in which every patient has a prediction, ordered by satir_no."""
    for key, g in long.groupby(CONFIG_KEYS):
        if len(g) != n_patients:
            print(f"Incomplete, skipped: {dict(zip(CONFIG_KEYS, key))} ({len(g)}/{n_patients} patients)")
            continue
        g = g.sort_values("satir_no")
        assert (g.satir_no.values == np.arange(1, n_patients + 1)).all(), key
        yield key, g, g.y_true.values, g.y_pred.values


def summarise(long, n_patients):
    """
    One row per configuration: pooled out-of-fold AUROC, AUPRC and Brier
    score, each with a bootstrap 95% CI; fold mean and SD of AUROC
    (secondary); the no-information Brier score prevalence * (1 - prevalence),
    which is also the no-skill AUPRC; calibration slope and intercept
    (logistic recalibration on the logit of the prediction).
    """
    boot = bootstrap_indices(n_patients)
    out = []
    for key, g, y, p in _complete_configs(long, n_patients):
        lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        brier = (y - p) ** 2
        auc_low, auc_high = _ci([auroc(y[i], p[i]) for i in boot])
        ap_low, ap_high = _ci([auprc(y[i], p[i]) for i in boot])
        brier_low, brier_high = _ci([brier[i].mean() for i in boot])
        fold_auc = [auroc(d.y_true.values, d.y_pred.values) for _, d in g.groupby("fold")]
        out.append(
            dict(
                zip(CONFIG_KEYS, key),
                n=len(y),
                n_events=int(y.sum()),
                prevalence=y.mean(),
                auroc=auroc(y, p),
                auroc_ci_low=auc_low,
                auroc_ci_high=auc_high,
                auroc_fold_mean=np.mean(fold_auc),
                auroc_fold_sd=np.std(fold_auc, ddof=1),
                auprc=auprc(y, p),
                auprc_ci_low=ap_low,
                auprc_ci_high=ap_high,
                brier=brier.mean(),
                brier_ci_low=brier_low,
                brier_ci_high=brier_high,
                brier_no_information=y.mean() * (1 - y.mean()),
                # Undefined when every patient gets the same prediction.
                calibration_slope=(
                    _logit_fit(np.column_stack([np.ones(len(y)), lp]), y.astype(float))[1]
                    if np.ptp(lp) > 1e-8 else np.nan
                ),
                calibration_intercept=_logit_fit(np.ones((len(y), 1)), y.astype(float), offset=lp)[0],
            )
        )
    return pd.DataFrame(out)


def calibration_table(long, n_patients):
    """Observed event rate against mean predicted risk in tenths of predicted risk, per configuration."""
    out = []
    for key, g, y, p in _complete_configs(long, n_patients):
        bins = pd.qcut(p, 10, labels=False, duplicates="drop")
        for b in np.unique(bins):
            sel = bins == b
            out.append(
                dict(zip(CONFIG_KEYS, key), bin=int(b) + 1, n=int(sel.sum()),
                     mean_predicted=p[sel].mean(), observed=y[sel].mean())
            )
    return pd.DataFrame(out)


def net_benefit(long, n_patients):
    """
    Decision curve: net benefit TP/n - FP/n * t / (1 - t) of the model and
    of treating everyone, per configuration and threshold t (treating no one
    has net benefit 0).
    """
    out = []
    for key, g, y, p in _complete_configs(long, n_patients):
        n = len(y)
        for t in NET_BENEFIT_THRESHOLDS:
            treat = p >= t
            odds = t / (1 - t)
            out.append(
                dict(
                    zip(CONFIG_KEYS, key),
                    threshold=t,
                    net_benefit_model=(treat & (y == 1)).sum() / n - (treat & (y == 0)).sum() / n * odds,
                    net_benefit_treat_all=y.mean() - (1 - y.mean()) * odds,
                )
            )
    return pd.DataFrame(out)


def paired_delta(a, b, keys, n_patients, label_a, label_b):
    """
    AUROC and AUPRC of b minus a on the same patients, per configuration,
    with paired bootstrap 95% CIs (the same resamples for both). The outcome
    must be identical in a and b.
    """
    boot = bootstrap_indices(n_patients)
    merged = a.merge(b, on=keys + ["satir_no"], suffixes=("_a", "_b"))
    out = []
    for key, g in merged.groupby(keys):
        if len(g) != n_patients:
            continue
        g = g.sort_values("satir_no")
        if not (g.y_true_a.values == g.y_true_b.values).all():
            raise ValueError(f"Outcomes differ between the compared predictions: {dict(zip(keys, key))}")
        y, pa, pb = g.y_true_a.values, g.y_pred_a.values, g.y_pred_b.values
        row = dict(zip(keys, key))
        for name, metric in (("auroc", auroc), ("auprc", auprc)):
            low, high = _ci([metric(y[i], pb[i]) - metric(y[i], pa[i]) for i in boot])
            row.update({
                f"{name}_{label_a}": metric(y, pa),
                f"{name}_{label_b}": metric(y, pb),
                f"delta_{name}": metric(y, pb) - metric(y, pa),
                f"delta_{name}_ci_low": low,
                f"delta_{name}_ci_high": high,
            })
        out.append(row)
    return pd.DataFrame(out)


def compare_experiments(exp_a, exp_b):
    """
    Paired AUROC and AUPRC differences, exp_b minus exp_a, for every configuration run
    in both, on the same patients and outer folds.
    """
    a, b = HypotensionClassifier(exp_a), HypotensionClassifier(exp_b)
    folds = a.read_folds()
    if not folds.equals(b.read_folds()):
        raise RuntimeError(f"{exp_a} and {exp_b} do not use the same outer folds.")

    la, lb = a.collect_predictions(), b.collect_predictions()
    if la is None or lb is None:
        raise RuntimeError("Both experiments need predictions; run them first.")
    delta = paired_delta(la, lb, CONFIG_KEYS, len(folds), exp_a, exp_b)
    out_file = os.path.join(RESULTS_ROOT, f"compare_{exp_b}_vs_{exp_a}.csv")
    delta.to_csv(out_file, index=False)
    print(f"Saved {out_file}")
    return delta


def main():
    parser = argparse.ArgumentParser(
        description="Post-spinal hypotension: nested cross-validation experiments.",
        epilog="Models: " + ", ".join(f"{i} {c['name']}" for i, c in HypotensionClassifier.MODELS_CONFIG.items())
        + ". Feature modes: 0 all predictors, 1 PCA, 2 SelectKBest F-test, 3 SelectKBest mutual information.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run an experiment (restartable: finished parts are skipped)")
    p.add_argument("experiment", choices=list(EXPERIMENTS))
    p.add_argument("--models", type=int, nargs="+", choices=list(HypotensionClassifier.MODELS_CONFIG))
    p.add_argument("--modes", type=int, nargs="+", choices=list(HypotensionClassifier.FEATURE_MODES))

    p = sub.add_parser("aggregate", help="pooled metrics of an experiment")
    p.add_argument("experiment", choices=list(EXPERIMENTS))

    p = sub.add_parser("compare", help="paired AUROC and AUPRC differences, experiment B minus experiment A")
    p.add_argument("exp_a", choices=list(EXPERIMENTS))
    p.add_argument("exp_b", choices=list(EXPERIMENTS))

    args = parser.parse_args()
    if args.command == "run":
        HypotensionClassifier(args.experiment).run_all(args.models, args.modes)
    elif args.command == "aggregate":
        HypotensionClassifier(args.experiment).aggregate()
    else:
        compare_experiments(args.exp_a, args.exp_b)


if __name__ == "__main__":
    main()
