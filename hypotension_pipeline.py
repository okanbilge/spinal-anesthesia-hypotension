#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Machine learning pipeline for the pre-induction prediction of post-spinal
hypotension in cesarean delivery.

Nine classifiers are evaluated under four feature-reduction schemes on a fixed,
reusable stratified 10-fold cross-validation split, for two predictor sets
(with and without serum syndecan-1). Hyperparameters are optimised with Optuna
inside each training fold; the corresponding validation fold is used only to
evaluate the final model (AUROC, AUPRC and Brier score).

See README.md for usage.
"""
import os
import sys
import json
import pickle
import warnings
from datetime import datetime
from functools import partial

import numpy as np
import pandas as pd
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

# Both locations can be overridden with environment variables so that the same
# code runs unchanged on a laptop and on a cluster.
DEFAULT_DATA_FILE = os.environ.get(
    "HYPOTENSION_DATA",
    os.path.join(PROJECT_ROOT, "data", "dataset.xlsx"),
)
DEFAULT_OUTPUT_PATH = os.environ.get(
    "HYPOTENSION_OUTPUT",
    os.path.join(PROJECT_ROOT, "experiments"),
)

# Accepted spellings of the binary outcome column, in order of preference.
# The second entry keeps the original (Turkish) data files readable as-is.
TARGET_COLUMN_CANDIDATES = ("hypotension", "hipotansiyon")

# Biomarker that is kept in the "with_syndecan_1" arm and dropped in the
# "without_syndecan_1" arm. The column must be present in the data.
SYNDECAN_COLUMN = "syndecan_1"

# Per-fold metrics reported in the study.
METRIC_KEYS = ("auroc", "auprc", "brier")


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
    Post-spinal hypotension prediction pipeline.

    - One stratified 10-fold split, saved as .npy and reused by every
      model, feature mode and predictor set.
    - Within each training fold, stratified inner 5-fold cross-validation
      is used for the Optuna search (and early stopping). The best
      configuration is refitted on the whole training fold; the validation
      fold is used only to evaluate it.
    - Per-fold AUROC, AUPRC and Brier score; out-of-fold probabilities are
      saved for further analysis (e.g. reliability curves).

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

    # Optuna trials per algorithm (80-200, by search-space size and cost).
    N_TRIALS = {
        "LogisticRegression": 100,
        "RandomForest": 150,
        "XGBoost": 200,
        "GradientBoosting": 150,
        "SVM": 80,
        "NeuralNetwork": 100,
        "LightGBM": 200,
        "CatBoost": 150,
        "ExtraTrees": 150,
    }

    # Stratified inner folds within each training fold for the Optuna search.
    N_INNER_FOLDS = 5

    def __init__(self, base_path=None):
        self.base_path = base_path or DEFAULT_OUTPUT_PATH
        base_path = self.base_path
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.with_syndecan_path = os.path.join(base_path, "with_syndecan_1")
        self.without_syndecan_path = os.path.join(base_path, "without_syndecan_1")

        # Fold splits directory
        self.fold_splits_path = os.path.join(base_path, "fold_splits")
        os.makedirs(self.fold_splits_path, exist_ok=True)

        for path in [self.with_syndecan_path, self.without_syndecan_path]:
            os.makedirs(os.path.join(path, "fold_results"), exist_ok=True)
            os.makedirs(os.path.join(path, "fold_models"), exist_ok=True)
            os.makedirs(os.path.join(path, "predictions"), exist_ok=True)

        self.n_folds = 10
        self.random_state = 42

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

    def save_fold_splits(self, X, y, include_syndecan):
        """Save fold indices to ensure consistency across all experiments."""
        synd_label = "with_syndecan" if include_syndecan else "without_syndecan"
        splits_file = os.path.join(
            self.fold_splits_path,
            f"fold_indices_{synd_label}.npy",
        )

        if os.path.exists(splits_file):
            print(f"Loading existing fold splits from {splits_file}")
            fold_data = np.load(splits_file, allow_pickle=True).item()
            return fold_data

        print(f"Creating new fold splits and saving to {splits_file}")
        skf = StratifiedKFold(
            n_splits=self.n_folds,
            shuffle=True,
            random_state=self.random_state,
        )

        fold_data = {}
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            fold_data[fold] = {
                "train_idx": train_idx,
                "val_idx": val_idx,
                "y_train": y.iloc[train_idx].values,
                "y_val": y.iloc[val_idx].values,
            }

        # Write to a private temporary file and rename it into place, so that
        # parallel jobs never read a partially written split file.
        tmp_file = f"{splits_file}.{os.getpid()}.tmp"
        with open(tmp_file, "wb") as f:
            np.save(f, fold_data)
        os.replace(tmp_file, splits_file)
        print(f"Saved {self.n_folds} fold splits")
        return fold_data

    def save_predictions(self, predictions, y_true, model_name, fold, include_syndecan, feature_mode, feat_dim):
        """Save out-of-fold probabilities as .npy (e.g. for reliability curves)."""
        save_path = self.with_syndecan_path if include_syndecan else self.without_syndecan_path

        mode_label = self.FEATURE_MODES[feature_mode]
        dim_label = "full" if feat_dim is None else str(feat_dim)

        pred_file = os.path.join(
            save_path,
            "predictions",
            f"{model_name}_{mode_label}_dim{dim_label}_fold{fold}_pred.npy",
        )

        pred_data = {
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

        target = None
        for candidate in TARGET_COLUMN_CANDIDATES:
            if candidate in df.columns:
                target = candidate
                break

        if target is None:
            raise ValueError(
                "Target column not found in data. Expected one of: "
                f"{list(TARGET_COLUMN_CANDIDATES)}"
            )

        df = df.dropna(subset=[target])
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
        n_layers = trial.suggest_int("n_layers", 2, 5)
        hidden_sizes = []
        for i in range(n_layers):
            h = trial.suggest_int(f"hidden_size_l{i}", 32, 512, step=32)
            hidden_sizes.append(h)
        dropout = trial.suggest_float("dropout", 0.1, 0.6)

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
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

        # Weighted loss for imbalance
        n_pos = float((y_train == 1).sum())
        n_neg = float((y_train == 0).sum())
        pos_weight = torch.tensor([n_neg / n_pos if n_pos > 0 else 1.0]).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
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

    # ==================== OPTUNA OBJECTIVES ====================
    # Each objective fits on one (inner training, inner validation) pair and
    # returns the validation AUROC; train_single_model averages it over the
    # inner folds. Early-stopping models also record, per inner fold, the
    # number of boosting rounds / epochs at which they stopped.
    @staticmethod
    def _record_stopping_point(trial, n_used):
        stops = trial.user_attrs.get("stopping_points", [])
        trial.set_user_attr("stopping_points", stops + [int(n_used)])

    def objective_lr(self, trial, X_train, y_train, X_val, y_val, feature_mode, feat_dim, use_scaler, scaler_type):
        C = trial.suggest_float("C", 1e-5, 1e3, log=True)
        penalty = trial.suggest_categorical("penalty", ["l1", "l2", "elasticnet"])
        solver = "saga"

        params = {
            "C": C,
            "penalty": penalty,
            "solver": solver,
            "max_iter": 3000,
            "random_state": self.random_state,
            "class_weight": "balanced",
            "tol": 1e-5,
        }

        if penalty == "elasticnet":
            params["l1_ratio"] = trial.suggest_float("l1_ratio", 0.0, 1.0)

        X_train_proc, X_val_proc, _, _, _, _ = self.preprocess_data(
            X_train,
            y_train,
            X_val,
            feature_mode=feature_mode,
            feat_dim=feat_dim,
            use_scaler=use_scaler,
            scaler_type=scaler_type,
        )

        model = LogisticRegression(**params)
        model.fit(X_train_proc, y_train)
        y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        if len(np.unique(y_val)) < 2:
            return 0.5
        return roc_auc_score(y_val, y_pred_proba)

    def objective_rf(self, trial, X_train, y_train, X_val, y_val, feature_mode, feat_dim, use_scaler, scaler_type):
        X_train_proc, X_val_proc, _, _, _, _ = self.preprocess_data(
            X_train,
            y_train,
            X_val,
            feature_mode=feature_mode,
            feat_dim=feat_dim,
            use_scaler=use_scaler,
            scaler_type=scaler_type,
        )

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 2000, step=100),
            "max_depth": trial.suggest_int("max_depth", 5, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 0.7, None]),
            "min_impurity_decrease": trial.suggest_float("min_impurity_decrease", 0.0, 0.1),
            "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
            "random_state": self.random_state,
            "class_weight": "balanced",
            "n_jobs": -1,
        }

        if params["bootstrap"]:
            params["max_samples"] = trial.suggest_float("max_samples", 0.5, 1.0)

        model = RandomForestClassifier(**params)
        model.fit(X_train_proc, y_train)
        y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        if len(np.unique(y_val)) < 2:
            return 0.5
        return roc_auc_score(y_val, y_pred_proba)

    def objective_xgb(self, trial, X_train, y_train, X_val, y_val, feature_mode, feat_dim, use_scaler, scaler_type):
        X_train_proc, X_val_proc, _, _, _, _ = self.preprocess_data(
            X_train,
            y_train,
            X_val,
            feature_mode=feature_mode,
            feat_dim=feat_dim,
            use_scaler=use_scaler,
            scaler_type=scaler_type,
        )

        n_pos = float((y_train == 1).sum())
        n_neg = float((y_train == 0).sum())
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 3000, step=100),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 0.5, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.5, 1.0),
            "gamma": trial.suggest_float("gamma", 0, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 100, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-5, 100, log=True),
            "max_delta_step": trial.suggest_int("max_delta_step", 0, 10),
            "random_state": self.random_state,
            "use_label_encoder": False,
            "eval_metric": "logloss",
            "scale_pos_weight": scale_pos_weight,
            "tree_method": "hist",
        }

        model = XGBClassifier(**params)
        model.fit(
            X_train_proc,
            y_train,
            eval_set=[(X_val_proc, y_val)],
            early_stopping_rounds=50,
            verbose=False,
        )
        self._record_stopping_point(trial, model.best_iteration + 1)
        y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        if len(np.unique(y_val)) < 2:
            return 0.5
        return roc_auc_score(y_val, y_pred_proba)

    def objective_gb(self, trial, X_train, y_train, X_val, y_val, feature_mode, feat_dim, use_scaler, scaler_type):
        X_train_proc, X_val_proc, _, _, _, _ = self.preprocess_data(
            X_train,
            y_train,
            X_val,
            feature_mode=feature_mode,
            feat_dim=feat_dim,
            use_scaler=use_scaler,
            scaler_type=scaler_type,
        )

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 2000, step=100),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 0.5, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 0.7, None]),
            "min_impurity_decrease": trial.suggest_float("min_impurity_decrease", 0.0, 0.1),
            "validation_fraction": 0.1,
            "n_iter_no_change": 50,
            "random_state": self.random_state,
        }

        model = GradientBoostingClassifier(**params)
        model.fit(X_train_proc, y_train)
        y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        if len(np.unique(y_val)) < 2:
            return 0.5
        return roc_auc_score(y_val, y_pred_proba)

    def objective_svm(self, trial, X_train, y_train, X_val, y_val, feature_mode, feat_dim, use_scaler, scaler_type):
        C = trial.suggest_float("C", 1e-3, 1e3, log=True)
        gamma = trial.suggest_categorical("gamma", ["scale", "auto"])
        kernel = trial.suggest_categorical("kernel", ["rbf", "poly", "sigmoid"])

        params = {
            "C": C,
            "gamma": gamma,
            "kernel": kernel,
            "probability": True,
            "random_state": self.random_state,
            "class_weight": "balanced",
            "max_iter": 5000,
        }

        if kernel == "poly":
            params["degree"] = trial.suggest_int("degree", 2, 5)
            params["coef0"] = trial.suggest_float("coef0", 0.0, 10.0)
        elif kernel == "sigmoid":
            params["coef0"] = trial.suggest_float("coef0", 0.0, 10.0)

        X_train_proc, X_val_proc, _, _, _, _ = self.preprocess_data(
            X_train,
            y_train,
            X_val,
            feature_mode=feature_mode,
            feat_dim=feat_dim,
            use_scaler=use_scaler,
            scaler_type=scaler_type,
        )

        model = SVC(**params)
        model.fit(X_train_proc, y_train)
        y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        if len(np.unique(y_val)) < 2:
            return 0.5
        return roc_auc_score(y_val, y_pred_proba)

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

        lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        batch_size = trial.suggest_int("batch_size", 16, 256, step=16)

        best_auc, _, n_epochs = self._train_torch_model(
            model,
            X_train_proc,
            y_train,
            X_val_proc,
            y_val,
            lr=lr,
            batch_size=batch_size,
            max_epochs=200,
            patience=20,
        )
        self._record_stopping_point(trial, n_epochs)

        return best_auc

    def objective_lgbm(self, trial, X_train, y_train, X_val, y_val, feature_mode, feat_dim, use_scaler, scaler_type):
        X_train_proc, X_val_proc, _, _, _, _ = self.preprocess_data(
            X_train,
            y_train,
            X_val,
            feature_mode=feature_mode,
            feat_dim=feat_dim,
            use_scaler=use_scaler,
            scaler_type=scaler_type,
        )

        n_pos = float((y_train == 1).sum())
        n_neg = float((y_train == 0).sum())
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 3000, step=100),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 0.5, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 300),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            # LightGBM ignores subsample unless bagging is enabled.
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-5, 100, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-5, 100, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "min_child_weight": trial.suggest_float("min_child_weight", 1e-5, 10, log=True),
            "random_state": self.random_state,
            "scale_pos_weight": scale_pos_weight,
            "verbose": -1,
        }

        model = LGBMClassifier(**params)
        model.fit(X_train_proc, y_train)
        y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        if len(np.unique(y_val)) < 2:
            return 0.5
        return roc_auc_score(y_val, y_pred_proba)

    def objective_catboost(self, trial, X_train, y_train, X_val, y_val, feature_mode, feat_dim, use_scaler, scaler_type):
        X_train_proc, X_val_proc, _, _, _, _ = self.preprocess_data(
            X_train,
            y_train,
            X_val,
            feature_mode=feature_mode,
            feat_dim=feat_dim,
            use_scaler=use_scaler,
            scaler_type=scaler_type,
        )

        n_pos = float((y_train == 1).sum())
        n_neg = float((y_train == 0).sum())
        scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0

        params = {
            "iterations": trial.suggest_int("iterations", 200, 2000, step=100),
            "depth": trial.suggest_int("depth", 3, 12),
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 0.5, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 10, log=True),
            "border_count": trial.suggest_int("border_count", 32, 255),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0, 10),
            "random_strength": trial.suggest_float("random_strength", 0, 10),
            "scale_pos_weight": scale_pos_weight,
            "random_state": self.random_state,
            "verbose": False,
            "early_stopping_rounds": 50,
            "allow_writing_files": False,
        }

        model = CatBoostClassifier(**params)
        model.fit(
            X_train_proc,
            y_train,
            eval_set=(X_val_proc, y_val),
            verbose=False,
        )
        self._record_stopping_point(trial, model.get_best_iteration() + 1)
        y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        if len(np.unique(y_val)) < 2:
            return 0.5
        return roc_auc_score(y_val, y_pred_proba)

    def objective_extratrees(
        self,
        trial,
        X_train,
        y_train,
        X_val,
        y_val,
        feature_mode,
        feat_dim,
        use_scaler,
        scaler_type,
    ):
        X_train_proc, X_val_proc, _, _, _, _ = self.preprocess_data(
            X_train,
            y_train,
            X_val,
            feature_mode=feature_mode,
            feat_dim=feat_dim,
            use_scaler=use_scaler,
            scaler_type=scaler_type,
        )

        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 2000, step=100),
            "max_depth": trial.suggest_int("max_depth", 5, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 0.7, None]),
            "min_impurity_decrease": trial.suggest_float("min_impurity_decrease", 0.0, 0.1),
            "bootstrap": trial.suggest_categorical("bootstrap", [True, False]),
            "random_state": self.random_state,
            "class_weight": "balanced",
            "n_jobs": -1,
        }

        if params["bootstrap"]:
            params["max_samples"] = trial.suggest_float("max_samples", 0.5, 1.0)

        model = ExtraTreesClassifier(**params)
        model.fit(X_train_proc, y_train)
        y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        if len(np.unique(y_val)) < 2:
            return 0.5
        return roc_auc_score(y_val, y_pred_proba)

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

        objective_map = {
            "LogisticRegression": self.objective_lr,
            "RandomForest": self.objective_rf,
            "XGBoost": self.objective_xgb,
            "GradientBoosting": self.objective_gb,
            "SVM": self.objective_svm,
            "NeuralNetwork": self.objective_nn,
            "LightGBM": self.objective_lgbm,
            "CatBoost": self.objective_catboost,
            "ExtraTrees": self.objective_extratrees,
        }
        objective = objective_map[model_name]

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

        # Early-stopping models (XGBoost, CatBoost, neural network): the refit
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
        if model_name == "LogisticRegression":
            params = {
                "C": best_params["C"],
                "penalty": best_params["penalty"],
                "solver": "saga",
                "max_iter": 3000,
                "random_state": self.random_state,
                "class_weight": "balanced",
                "tol": 1e-5,
            }
            if best_params["penalty"] == "elasticnet":
                params["l1_ratio"] = best_params["l1_ratio"]

            model = LogisticRegression(**params)
            model.fit(X_fit_proc, y_fit)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        elif model_name == "RandomForest":
            params = dict(best_params)
            params["random_state"] = self.random_state
            params["class_weight"] = "balanced"
            params["n_jobs"] = -1

            model = RandomForestClassifier(**params)
            model.fit(X_fit_proc, y_fit)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        elif model_name == "XGBoost":
            params = dict(best_params)
            params["random_state"] = self.random_state
            params["use_label_encoder"] = False
            params["eval_metric"] = "logloss"
            params["tree_method"] = "hist"
            params["n_estimators"] = refit_iterations

            n_pos = float((y_fit == 1).sum())
            n_neg = float((y_fit == 0).sum())
            params["scale_pos_weight"] = n_neg / n_pos if n_pos > 0 else 1.0

            model = XGBClassifier(**params)
            model.fit(X_fit_proc, y_fit, verbose=False)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        elif model_name == "GradientBoosting":
            params = dict(best_params)
            params["validation_fraction"] = 0.1
            params["n_iter_no_change"] = 50
            params["random_state"] = self.random_state

            model = GradientBoostingClassifier(**params)
            model.fit(X_fit_proc, y_fit)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        elif model_name == "SVM":
            params = dict(best_params)
            params["probability"] = True
            params["random_state"] = self.random_state
            params["class_weight"] = "balanced"
            params["max_iter"] = 5000

            model = SVC(**params)
            model.fit(X_fit_proc, y_fit)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        elif model_name == "NeuralNetwork":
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
                max_epochs=refit_iterations,
            )

            model.eval()
            device = next(model.parameters()).device
            with torch.no_grad():
                X_val_t = torch.tensor(X_val_proc, dtype=torch.float32).to(device)
                logits = model(X_val_t).cpu().numpy()

            y_pred_proba = 1.0 / (1.0 + np.exp(-logits))

        elif model_name == "LightGBM":
            params = dict(best_params)
            params["subsample_freq"] = 1
            params["random_state"] = self.random_state
            params["verbose"] = -1

            n_pos = float((y_fit == 1).sum())
            n_neg = float((y_fit == 0).sum())
            params["scale_pos_weight"] = n_neg / n_pos if n_pos > 0 else 1.0

            model = LGBMClassifier(**params)
            model.fit(X_fit_proc, y_fit)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        elif model_name == "CatBoost":
            params = dict(best_params)
            params["random_state"] = self.random_state
            params["verbose"] = False
            params["allow_writing_files"] = False
            params["iterations"] = refit_iterations

            n_pos = float((y_fit == 1).sum())
            n_neg = float((y_fit == 0).sum())
            params["scale_pos_weight"] = n_neg / n_pos if n_pos > 0 else 1.0

            model = CatBoostClassifier(**params)
            model.fit(X_fit_proc, y_fit, verbose=False)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        elif model_name == "ExtraTrees":
            params = dict(best_params)
            params["random_state"] = self.random_state
            params["class_weight"] = "balanced"
            params["n_jobs"] = -1

            model = ExtraTreesClassifier(**params)
            model.fit(X_fit_proc, y_fit)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]

        else:
            raise ValueError(f"Model {model_name} not supported in final training.")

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

    # ==================== SINGLE FOLD EXPERIMENT ====================
    def run_experiment_single_model_for_fold(
        self,
        X,
        y,
        model_id,
        include_syndecan,
        fold_to_run,
        feature_mode,
    ):
        """
        Run only ONE fold for a given (model, syndecan, feature_mode).
        Saves the fitted model, per-fold metrics (JSON) and out-of-fold
        probabilities (.npy).
        """
        if fold_to_run < 1 or fold_to_run > self.n_folds:
            raise ValueError(f"fold_to_run must be in [1, {self.n_folds}], got {fold_to_run}")

        if feature_mode not in self.FEATURE_MODES:
            raise ValueError(f"feature_mode must be in {list(self.FEATURE_MODES.keys())}, got {feature_mode}")

        model_config = self.get_model_info(model_id)
        model_name = model_config["name"]
        mode_label = self.FEATURE_MODES[feature_mode]

        # Without this column the two arms would be identical and the
        # syndecan-1 ablation meaningless, so fail loudly.
        if SYNDECAN_COLUMN not in X.columns:
            raise ValueError(
                f"Column '{SYNDECAN_COLUMN}' not found in the data; it is required "
                "for the with/without syndecan-1 comparison."
            )

        if include_syndecan:
            X_data = X.copy()
            save_path = self.with_syndecan_path
            synd_label = "with_syndecan_1"
        else:
            X_data = X.drop([SYNDECAN_COLUMN], axis=1)
            save_path = self.without_syndecan_path
            synd_label = "without_syndecan_1"

        print("\n" + "=" * 60)
        print("Running SINGLE FOLD experiment")
        print(f"  Model      : {model_name} (id={model_id})")
        print(f"  Syndecan   : {synd_label}")
        print(f"  Fold       : {fold_to_run}/{self.n_folds}")
        print(f"  FeatureMode: {feature_mode} ({mode_label})")
        print("=" * 60)

        # Load or create fold splits
        fold_data = self.save_fold_splits(X_data, y, include_syndecan)

        if fold_to_run not in fold_data:
            raise RuntimeError(f"Fold {fold_to_run} not found in saved splits.")

        fold_info = fold_data[fold_to_run]
        train_idx = fold_info["train_idx"]
        val_idx = fold_info["val_idx"]

        X_train_raw = X_data.iloc[train_idx].values
        X_val_raw = X_data.iloc[val_idx].values
        y_train = fold_info["y_train"]
        y_val = fold_info["y_val"]

        # Feature dimensions
        if feature_mode == 0:
            dims_list = [None]
        else:
            dims_list = self.FEATURE_DIMS

        all_metrics = {}

        for feat_dim in dims_list:
            dim_label = "full" if feat_dim is None else str(feat_dim)
            exp_name = f"{synd_label}_{model_name}_{mode_label}_dim{dim_label}_fold{fold_to_run}"

            print(f"\n>>> Experiment: {exp_name}")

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

            metrics = result["metrics"]
            metrics_extended = {
                **metrics,
                "model_name": model_name,
                "model_id": model_id,
                "include_syndecan": int(include_syndecan),
                "feature_mode": feature_mode,
                "feature_mode_label": mode_label,
                "feat_dim": -1 if feat_dim is None else int(feat_dim),
                "dim_label": dim_label,
                "fold": fold_to_run,
                "best_inner_auroc": result["best_inner_auroc"],
                "refit_iterations": result["refit_iterations"],
                "best_params": result["best_params"],
            }

            # Save fold model
            fold_model_path = os.path.join(save_path, "fold_models", f"{exp_name}_model.pkl")
            with open(fold_model_path, "wb") as f:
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
                        "fold": fold_to_run,
                    },
                    f,
                )

            # Save fold results
            fold_results_path = os.path.join(save_path, "fold_results", f"{exp_name}_results.json")
            with open(fold_results_path, "w") as f:
                json.dump(metrics_extended, f, indent=4)

            # Save predictions as .npy
            pred_file = self.save_predictions(
                result["predictions"],
                y_val,
                model_name,
                fold_to_run,
                include_syndecan,
                feature_mode,
                feat_dim,
            )

            print(f"  {model_name} | mode={mode_label}, dim={dim_label}:")
            print(f"    AUROC={metrics['auroc']:.4f}, AUPRC={metrics['auprc']:.4f}, Brier={metrics['brier']:.4f}")
            print(f"    Predictions saved: {pred_file}")

            all_metrics[dim_label] = metrics_extended

        print("\n" + "=" * 60)
        print("Completed SINGLE FOLD experiment")
        print("=" * 60 + "\n")

        return all_metrics

    # ==================== AGGREGATION ====================
    def aggregate_all_results(self):
        """
        Summarise every per-fold JSON into one CSV.

        One row per (predictor set, model, feature mode, dimension) with the
        mean and standard deviation across folds of AUROC, AUPRC and Brier
        score, the outcome prevalence (the no-skill AUPRC; the no-information
        Brier score is prevalence * (1 - prevalence)), and the change in mean
        AUROC / AUPRC relative to the same model trained on all predictors.
        """
        print("\n" + "=" * 60)
        print("AGGREGATING ALL RESULTS")
        print("=" * 60 + "\n")

        records = []
        for path in (self.with_syndecan_path, self.without_syndecan_path):
            fold_dir = os.path.join(path, "fold_results")
            if not os.path.isdir(fold_dir):
                continue
            for fname in sorted(os.listdir(fold_dir)):
                if not fname.endswith("_results.json"):
                    continue
                with open(os.path.join(fold_dir, fname), "r") as f:
                    rec = json.load(f)
                if not all(k in rec for k in METRIC_KEYS + ("n", "n_events")):
                    print(f"Skipping {fname}: not written by this version of the pipeline.")
                    continue
                records.append(rec)

        if not records:
            print("No results found to aggregate.")
            return None

        folds = pd.DataFrame(records)
        keys = ["include_syndecan", "model_name", "feature_mode", "feature_mode_label", "feat_dim", "dim_label"]
        grouped = folds.groupby(keys)

        summary = grouped.size().rename("n_folds").to_frame()
        for m in METRIC_KEYS:
            summary[f"mean_{m}"] = grouped[m].mean()
            # Population SD across folds (ddof=0).
            summary[f"sd_{m}"] = grouped[m].std(ddof=0)
        summary["prevalence"] = grouped["n_events"].sum() / grouped["n"].sum()
        summary = summary.reset_index()

        # Change relative to the full-feature model of the same algorithm and
        # predictor set (zero for the full-feature rows themselves).
        baseline = summary.loc[
            summary["feature_mode_label"] == "nofeat",
            ["include_syndecan", "model_name", "mean_auroc", "mean_auprc"],
        ].rename(columns={"mean_auroc": "_base_auroc", "mean_auprc": "_base_auprc"})
        summary = summary.merge(baseline, on=["include_syndecan", "model_name"], how="left")
        summary["delta_auroc"] = summary["mean_auroc"] - summary["_base_auroc"]
        summary["delta_auprc"] = summary["mean_auprc"] - summary["_base_auprc"]
        summary = summary.drop(columns=["_base_auroc", "_base_auprc"])

        summary = summary.sort_values(
            ["include_syndecan", "model_name", "feature_mode", "feat_dim"],
            ascending=[False, True, True, True],
        ).reset_index(drop=True)

        incomplete = int((summary["n_folds"] < self.n_folds).sum())
        if incomplete:
            print(f"Note: {incomplete} configuration(s) have fewer than {self.n_folds} folds (see n_folds).")

        out_file = os.path.join(self.base_path, f"summary_metrics_{self.timestamp}.csv")
        summary.to_csv(out_file, index=False)
        print(f"Saved aggregated results to {out_file}")
        return summary


def print_usage():
    print("Usage:")
    print("  1) Run a single fold (one process per combination, e.g. a cluster job array):")
    print("     python hypotension_pipeline.py MODEL_ID SYNDECAN FOLD_ID FEATURE_MODE")
    print("       MODEL_ID     : 0..8")
    for mid, cfg in HypotensionClassifier.MODELS_CONFIG.items():
        print(f"                      {mid}: {cfg['name']}")
    print("       SYNDECAN     : 0 (without syndecan_1), 1 (with syndecan_1)")
    print("       FOLD_ID      : 1..10")
    print("       FEATURE_MODE : 0 nofeat | 1 pca | 2 fs_fclassif | 3 fs_mutual_info")
    print()
    print("  2) Aggregate every fold result into a single CSV:")
    print("     python hypotension_pipeline.py aggregate")
    print()
    print("Examples:")
    print("  python hypotension_pipeline.py 0 1 3 0       # model=0, with syndecan_1, fold=3, nofeat")
    print("  python hypotension_pipeline.py aggregate")
    print()
    print("Paths are taken from the HYPOTENSION_DATA and HYPOTENSION_OUTPUT")
    print("environment variables when set, otherwise from the repository defaults:")
    print(f"  data   : {DEFAULT_DATA_FILE}")
    print(f"  output : {DEFAULT_OUTPUT_PATH}")


if __name__ == "__main__":
    clf = HypotensionClassifier()
    DATA_FILE = DEFAULT_DATA_FILE

    if len(sys.argv) == 5 and sys.argv[1] != "aggregate":
        # Single-fold mode, one process per (model, syndecan, fold, feature mode).
        model_id = int(sys.argv[1])
        include_syndecan = bool(int(sys.argv[2]))
        fold_id = int(sys.argv[3])
        feature_mode = int(sys.argv[4])

        print("[MAIN] Running single fold:")
        print(f"       DATA_FILE        = {DATA_FILE}")
        print(f"       OUTPUT_PATH      = {clf.base_path}")
        print(f"       model_id         = {model_id}")
        print(f"       include_syndecan = {include_syndecan}")
        print(f"       fold_id          = {fold_id}")
        print(f"       feature_mode     = {feature_mode}")

        X, y = clf.read_data(DATA_FILE)

        clf.run_experiment_single_model_for_fold(
            X=X,
            y=y,
            model_id=model_id,
            include_syndecan=include_syndecan,
            fold_to_run=fold_id,
            feature_mode=feature_mode,
        )

    elif len(sys.argv) == 2 and sys.argv[1] == "aggregate":
        print("[MAIN] Aggregating all fold results into a CSV...")
        clf.aggregate_all_results()

    else:
        print("Unknown or missing arguments.\n")
        print_usage()
        sys.exit(1)
