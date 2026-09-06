#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Machine learning pipeline for the prediction of intraoperative/post-induction
hypotension.

The pipeline evaluates nine classifiers under four feature-reduction schemes
with a fixed, reusable 10-fold stratified cross-validation split, and reports
per-fold metrics, aggregated summaries and voting-ensemble results for two
predictor sets (with and without syndecan-1).

See README.md for usage.
"""
import os
import sys
import json
import pickle
import warnings
from datetime import datetime
import re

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
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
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

# Optional predictor that is ablated in the "without_syndecan_1" arm.
SYNDECAN_COLUMN = "syndecan_1"


class TorchMLP(nn.Module):
    """Enhanced MLP with residual connections for binary classification."""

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
    Enhanced Hypotension prediction pipeline with:
    - Consistent fold splits saved as .npy
    - Ensemble models (Voting ensembles)
    - Additional strong models (LightGBM, CatBoost, ExtraTrees)
    - Enhanced hyperparameter search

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
            os.makedirs(os.path.join(path, "models"), exist_ok=True)
            os.makedirs(os.path.join(path, "results"), exist_ok=True)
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

        np.save(splits_file, fold_data)
        print(f"Saved {self.n_folds} fold splits")
        return fold_data

    def save_predictions(self, predictions, y_true, model_name, fold, include_syndecan, feature_mode, feat_dim):
        """Save predictions as .npy for ensemble analysis."""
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
            "y_pred": predictions["class"],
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
        df.columns = df.columns.str.strip()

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
        y = df[target]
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
        """Preprocessing with enhanced feature selection options."""
        imputer = self.get_imputer()
        X_train_imp = imputer.fit_transform(X_train)
        X_val_imp = imputer.transform(X_val)

        pca = None
        selector = None

        if feature_mode == 1:  # PCA
            if feat_dim is None:
                raise ValueError("feat_dim must be set for PCA.")
            n_components = min(feat_dim, X_train_imp.shape[1])
            pca = PCA(n_components=n_components, random_state=self.random_state)
            X_train_feat = pca.fit_transform(X_train_imp)
            X_val_feat = pca.transform(X_val_imp)

        elif feature_mode == 2:  # SelectKBest f_classif
            if feat_dim is None:
                raise ValueError("feat_dim must be set for FS.")
            k = min(feat_dim, X_train_imp.shape[1])
            selector = SelectKBest(score_func=f_classif, k=k)
            X_train_feat = selector.fit_transform(X_train_imp, y_train)
            X_val_feat = selector.transform(X_val_imp)

        elif feature_mode == 3:  # SelectKBest mutual_info
            if feat_dim is None:
                raise ValueError("feat_dim must be set for FS.")
            k = min(feat_dim, X_train_imp.shape[1])
            selector = SelectKBest(score_func=mutual_info_classif, k=k)
            X_train_feat = selector.fit_transform(X_train_imp, y_train)
            X_val_feat = selector.transform(X_val_imp)

        else:  # No feature reduction
            X_train_feat = X_train_imp
            X_val_feat = X_val_imp

        scaler = None
        if use_scaler:
            scaler = self.get_scalers()[scaler_type]
            X_train_proc = scaler.fit_transform(X_train_feat)
            X_val_proc = scaler.transform(X_val_feat)
        else:
            X_train_proc = X_train_feat
            X_val_proc = X_val_feat

        return X_train_proc, X_val_proc, imputer, scaler, pca, selector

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
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = model.to(device)

        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        y_train_t = torch.tensor(y_train, dtype=torch.float32)
        X_val_t = torch.tensor(X_val, dtype=torch.float32)
        y_val_t = torch.tensor(y_val, dtype=torch.float32)

        train_ds = TensorDataset(X_train_t, y_train_t)
        val_ds = TensorDataset(X_val_t, y_val_t)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        # Weighted loss for imbalance
        n_pos = float((y_train == 1).sum())
        n_neg = float((y_train == 0).sum())
        pos_weight = torch.tensor([n_neg / n_pos if n_pos > 0 else 1.0]).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=5,
            verbose=False,
        )

        best_val_auc = 0.5
        best_state = None
        epochs_no_improve = 0

        for _ in range(max_epochs):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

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
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if epochs_no_improve >= patience:
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        return best_val_auc, model

    # ==================== OPTUNA OBJECTIVES ====================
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
        model, _, _ = self._build_torch_model_from_trial(input_dim, trial)

        lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        batch_size = trial.suggest_int("batch_size", 16, 256, step=16)

        best_auc, _ = self._train_torch_model(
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
        }

        model = CatBoostClassifier(**params)
        model.fit(
            X_train_proc,
            y_train,
            eval_set=(X_val_proc, y_val),
            verbose=False,
        )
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
    def calculate_metrics(self, y_true, y_pred, y_pred_proba):
        metrics = {}
        unique_classes = np.unique(y_true)

        if len(unique_classes) == 2:
            try:
                metrics["auc"] = roc_auc_score(y_true, y_pred_proba)
            except ValueError:
                metrics["auc"] = float("nan")
        else:
            metrics["auc"] = float("nan")

        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        metrics["precision"] = precision_score(y_true, y_pred, zero_division=0)
        metrics["recall"] = recall_score(y_true, y_pred, zero_division=0)
        metrics["f1"] = f1_score(y_true, y_pred, zero_division=0)

        try:
            cm = confusion_matrix(y_true, y_pred)
            metrics["confusion_matrix"] = cm.tolist()
        except Exception:
            metrics["confusion_matrix"] = None

        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba, drop_intermediate=False)
        metrics["fpr"] = fpr.tolist()
        metrics["tpr"] = tpr.tolist()
        metrics["thresholds"] = thresholds.tolist()

        return metrics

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
        print(f"  Training {model_name} | feature_mode={feature_mode}, feat_dim={feat_dim}")

        # Determine number of trials based on model complexity
        n_trials_map = {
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

        n_trials = n_trials_map.get(model_name, 100)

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

        if model_name not in objective_map:
            raise ValueError(f"Unknown model: {model_name}")

        study.optimize(
            lambda trial: objective_map[model_name](
                trial,
                X_train,
                y_train,
                X_val,
                y_val,
                feature_mode,
                feat_dim,
                use_scaler,
                scaler_type,
            ),
            n_trials=n_trials,
            show_progress_bar=False,
        )

        best_params = study.best_params

        # Final preprocessing
        X_train_proc, X_val_proc, imputer, scaler, pca, selector = self.preprocess_data(
            X_train,
            y_train,
            X_val,
            feature_mode=feature_mode,
            feat_dim=feat_dim,
            use_scaler=use_scaler,
            scaler_type=scaler_type,
        )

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
                params["l1_ratio"] = best_params.get("l1_ratio", 0.5)

            model = LogisticRegression(**params)
            model.fit(X_train_proc, y_train)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]
            y_pred = model.predict(X_val_proc)

        elif model_name == "RandomForest":
            params = dict(best_params)
            params["random_state"] = self.random_state
            params["class_weight"] = "balanced"
            params["n_jobs"] = -1

            model = RandomForestClassifier(**params)
            model.fit(X_train_proc, y_train)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]
            y_pred = model.predict(X_val_proc)

        elif model_name == "XGBoost":
            params = dict(best_params)
            params["random_state"] = self.random_state
            params["use_label_encoder"] = False
            params["eval_metric"] = "logloss"

            n_pos = float((y_train == 1).sum())
            n_neg = float((y_train == 0).sum())
            params["scale_pos_weight"] = n_neg / n_pos if n_pos > 0 else 1.0

            model = XGBClassifier(**params)
            model.fit(
                X_train_proc,
                y_train,
                eval_set=[(X_val_proc, y_val)],
                early_stopping_rounds=50,
                verbose=False,
            )
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]
            y_pred = model.predict(X_val_proc)

        elif model_name == "GradientBoosting":
            params = dict(best_params)
            params["random_state"] = self.random_state

            model = GradientBoostingClassifier(**params)
            model.fit(X_train_proc, y_train)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]
            y_pred = model.predict(X_val_proc)

        elif model_name == "SVM":
            params = dict(best_params)
            params["probability"] = True
            params["random_state"] = self.random_state
            params["class_weight"] = "balanced"
            params["max_iter"] = 5000

            model = SVC(**params)
            model.fit(X_train_proc, y_train)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]
            y_pred = model.predict(X_val_proc)

        elif model_name == "NeuralNetwork":
            input_dim = X_train_proc.shape[1]

            hidden_sizes = []
            n_layers = best_params.get("n_layers", 3)
            for i in range(n_layers):
                h = best_params.get(f"hidden_size_l{i}", 64)
                hidden_sizes.append(h)

            dropout = best_params.get("dropout", 0.3)
            lr = best_params.get("lr", 1e-3)
            batch_size = best_params.get("batch_size", 32)

            model = TorchMLP(
                input_dim=input_dim,
                hidden_sizes=hidden_sizes,
                dropout=dropout,
            )

            _, model = self._train_torch_model(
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

            model.eval()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            with torch.no_grad():
                X_val_t = torch.tensor(X_val_proc, dtype=torch.float32).to(device)
                logits = model(X_val_t).cpu().numpy()

            y_pred_proba = 1.0 / (1.0 + np.exp(-logits))
            y_pred = (y_pred_proba > 0.5).astype(int)

        elif model_name == "LightGBM":
            params = dict(best_params)
            params["random_state"] = self.random_state
            params["verbose"] = -1

            n_pos = float((y_train == 1).sum())
            n_neg = float((y_train == 0).sum())
            params["scale_pos_weight"] = n_neg / n_pos if n_pos > 0 else 1.0

            model = LGBMClassifier(**params)
            model.fit(X_train_proc, y_train)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]
            y_pred = model.predict(X_val_proc)

        elif model_name == "CatBoost":
            params = dict(best_params)
            params["random_state"] = self.random_state
            params["verbose"] = False

            n_pos = float((y_train == 1).sum())
            n_neg = float((y_train == 0).sum())
            params["scale_pos_weight"] = n_neg / n_pos if n_pos > 0 else 1.0

            model = CatBoostClassifier(**params)
            model.fit(X_train_proc, y_train, verbose=False)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]
            y_pred = model.predict(X_val_proc)

        elif model_name == "ExtraTrees":
            params = dict(best_params)
            params["random_state"] = self.random_state
            params["class_weight"] = "balanced"
            params["n_jobs"] = -1

            model = ExtraTreesClassifier(**params)
            model.fit(X_train_proc, y_train)
            y_pred_proba = model.predict_proba(X_val_proc)[:, 1]
            y_pred = model.predict(X_val_proc)

        else:
            raise ValueError(f"Model {model_name} not supported in final training.")

        metrics = self.calculate_metrics(y_val, y_pred, y_pred_proba)

        return {
            "model": model,
            "imputer": imputer,
            "scaler": scaler,
            "pca": pca,
            "selector": selector,
            "best_params": best_params,
            "metrics": metrics,
            "feature_mode": feature_mode,
            "feat_dim": feat_dim,
            "predictions": {
                "proba": y_pred_proba,
                "class": y_pred,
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
        Saves predictions as .npy for ensemble analysis.
        """
        if fold_to_run < 1 or fold_to_run > self.n_folds:
            raise ValueError(f"fold_to_run must be in [1, {self.n_folds}], got {fold_to_run}")

        if feature_mode not in self.FEATURE_MODES:
            raise ValueError(f"feature_mode must be in {list(self.FEATURE_MODES.keys())}, got {feature_mode}")

        model_config = self.get_model_info(model_id)
        model_name = model_config["name"]
        mode_label = self.FEATURE_MODES[feature_mode]

        if include_syndecan:
            X_data = X.copy()
            save_path = self.with_syndecan_path
            synd_label = "with_syndecan_1"
        else:
            X_data = (
                X.drop([SYNDECAN_COLUMN], axis=1)
                if SYNDECAN_COLUMN in X.columns
                else X.copy()
            )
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
            print(f"    AUC={metrics['auc']:.4f}, Acc={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}")
            print(f"    Predictions saved: {pred_file}")

            all_metrics[dim_label] = metrics_extended

        print("\n" + "=" * 60)
        print("Completed SINGLE FOLD experiment")
        print("=" * 60 + "\n")

        return all_metrics

    # ==================== ENSEMBLE ANALYSIS ====================
    def analyze_ensembles(self, include_syndecan, feature_mode=0, feat_dim=None):
        """
        Analyze ensemble performance using saved predictions.
        Creates voting ensembles across all folds.
        """
        synd_label = "with_syndecan_1" if include_syndecan else "without_syndecan_1"
        save_path = self.with_syndecan_path if include_syndecan else self.without_syndecan_path
        pred_path = os.path.join(save_path, "predictions")

        mode_label = self.FEATURE_MODES[feature_mode]
        dim_label = "full" if feat_dim is None else str(feat_dim)

        print("\n" + "=" * 60)
        print(f"ENSEMBLE ANALYSIS: {synd_label} | {mode_label} | dim={dim_label}")
        print("=" * 60)

        # Collect predictions for all models and folds
        model_predictions = {}  # model_name -> {fold -> predictions}

        pattern = re.compile(
            rf"(?P<model>[A-Za-z0-9]+)_{mode_label}_dim{dim_label}_fold(?P<fold>\d+)_pred\.npy"
        )

        if not os.path.isdir(pred_path):
            print("Prediction directory not found:", pred_path)
            return

        for fname in os.listdir(pred_path):
            if not fname.endswith("_pred.npy"):
                continue

            m = pattern.match(fname)
            if not m:
                continue

            model_name = m.group("model")
            fold = int(m.group("fold"))

            pred_data = np.load(os.path.join(pred_path, fname), allow_pickle=True).item()

            if model_name not in model_predictions:
                model_predictions[model_name] = {}

            model_predictions[model_name][fold] = pred_data

        if not model_predictions:
            print("No predictions found for ensemble analysis.")
            return

        print(f"Found predictions for {len(model_predictions)} models")

        # Calculate individual model performance
        model_aucs = {}
        for model_name, fold_preds in model_predictions.items():
            aucs = []
            for _, pred_data in fold_preds.items():
                y_true = pred_data["y_true"]
                y_proba = pred_data["y_pred_proba"]

                if len(np.unique(y_true)) == 2:
                    try:
                        auc = roc_auc_score(y_true, y_proba)
                        aucs.append(auc)
                    except Exception:
                        pass

            if aucs:
                model_aucs[model_name] = float(np.mean(aucs))
                print(f"  {model_name}: Mean AUC = {model_aucs[model_name]:.4f}")

        # Voting Ensemble (average probabilities)
        print("\n--- Voting Ensemble (All Models) ---")
        voting_results = []

        for fold in range(1, self.n_folds + 1):
            fold_probas = []
            y_true = None

            for model_name, fold_preds in model_predictions.items():
                if fold not in fold_preds:
                    continue

                pred_data = fold_preds[fold]
                fold_probas.append(pred_data["y_pred_proba"])

                if y_true is None:
                    y_true = pred_data["y_true"]

            if len(fold_probas) > 0 and y_true is not None:
                avg_proba = np.mean(fold_probas, axis=0)

                if len(np.unique(y_true)) == 2:
                    try:
                        auc = roc_auc_score(y_true, avg_proba)
                        voting_results.append(auc)
                        print(f"  Fold {fold}: AUC = {auc:.4f}")
                    except Exception:
                        pass

        if voting_results:
            print(f"  Voting Ensemble Mean AUC: {np.mean(voting_results):.4f} ± {np.std(voting_results):.4f}")

        # Top-3 Models Voting Ensemble
        if len(model_aucs) >= 3:
            print("\n--- Top-3 Models Voting Ensemble ---")
            top3_models = sorted(model_aucs.items(), key=lambda x: x[1], reverse=True)[:3]
            top3_names = [m[0] for m in top3_models]
            print("  Top 3 models:", ", ".join([f"{n} ({model_aucs[n]:.4f})" for n in top3_names]))

            top3_voting_results = []

            for fold in range(1, self.n_folds + 1):
                fold_probas = []
                y_true = None

                for model_name in top3_names:
                    if model_name in model_predictions and fold in model_predictions[model_name]:
                        pred_data = model_predictions[model_name][fold]
                        fold_probas.append(pred_data["y_pred_proba"])

                        if y_true is None:
                            y_true = pred_data["y_true"]

                if len(fold_probas) == 3 and y_true is not None:
                    avg_proba = np.mean(fold_probas, axis=0)

                    if len(np.unique(y_true)) == 2:
                        try:
                            auc = roc_auc_score(y_true, avg_proba)
                            top3_voting_results.append(auc)
                            print(f"  Fold {fold}: AUC = {auc:.4f}")
                        except Exception:
                            pass

            if top3_voting_results:
                print(
                    f"  Top-3 Voting Ensemble Mean AUC: {np.mean(top3_voting_results):.4f} ± {np.std(top3_voting_results):.4f}"
                )

        print("\n" + "=" * 60)
        print("ENSEMBLE ANALYSIS COMPLETED")
        print("=" * 60 + "\n")

    # ==================== AGGREGATION ====================
    def aggregate_all_results(self):
        """Aggregate results across all folds to a CSV."""
        print("\n" + "=" * 60)
        print("AGGREGATING ALL RESULTS")
        print("=" * 60 + "\n")

        def collect_summaries_for_path(path, include_syndecan_flag):
            fold_dir = os.path.join(path, "fold_results")
            if not os.path.isdir(fold_dir):
                return []

            pattern = re.compile(
                r"^(with_syndecan_1|without_syndecan_1)_"
                r"(?P<model>[A-Za-z0-9]+)_"
                r"(?P<mode>nofeat|pca|fs_fclassif|fs_mutual_info)_dim"
                r"(?P<dim>(?:full|\d+))_fold"
                r"(?P<fold>\d+)_results\.json$"
            )

            groups = {}

            for fname in os.listdir(fold_dir):
                if not fname.endswith("_results.json"):
                    continue

                m = pattern.match(fname)
                if not m:
                    continue

                full_path = os.path.join(fold_dir, fname)
                with open(full_path, "r") as f:
                    metrics = json.load(f)

                key = (
                    metrics["model_name"],
                    metrics["feature_mode_label"],
                    metrics["dim_label"],
                    include_syndecan_flag,
                )

                groups.setdefault(key, []).append(metrics)

            summaries = []
            for (model_name, mode_label, dim_label, inc_syn), mets in groups.items():
                aucs = [m["auc"] for m in mets if not np.isnan(m["auc"])]
                accs = [m["accuracy"] for m in mets]
                pres = [m["precision"] for m in mets]
                recs = [m["recall"] for m in mets]
                f1s = [m["f1"] for m in mets]

                if aucs:
                    mean_auc = float(np.mean(aucs))
                    std_auc = float(np.std(aucs))
                else:
                    mean_auc = float("nan")
                    std_auc = float("nan")

                mean_acc = float(np.mean(accs)) if accs else float("nan")
                std_acc = float(np.std(accs)) if accs else float("nan")
                mean_pre = float(np.mean(pres)) if pres else float("nan")
                std_pre = float(np.std(pres)) if pres else float("nan")
                mean_rec = float(np.mean(recs)) if recs else float("nan")
                std_rec = float(np.std(recs)) if recs else float("nan")
                mean_f1 = float(np.mean(f1s)) if f1s else float("nan")
                std_f1 = float(np.std(f1s)) if f1s else float("nan")

                best_m = max(
                    mets,
                    key=lambda m: m["auc"] if not np.isnan(m["auc"]) else -np.inf,
                )
                best_fold = best_m["fold"]

                summaries.append(
                    {
                        "model_name": model_name,
                        "feature_mode_label": mode_label,
                        "dim_label": dim_label,
                        "include_syndecan": inc_syn,
                        "mean_auc": mean_auc,
                        "std_auc": std_auc,
                        "mean_accuracy": mean_acc,
                        "std_accuracy": std_acc,
                        "mean_precision": mean_pre,
                        "std_precision": std_pre,
                        "mean_recall": mean_rec,
                        "std_recall": std_rec,
                        "mean_f1": mean_f1,
                        "std_f1": std_f1,
                        "best_fold": best_fold,
                    }
                )
            return summaries

        all_summaries = []
        all_summaries.extend(collect_summaries_for_path(self.with_syndecan_path, 1))
        all_summaries.extend(collect_summaries_for_path(self.without_syndecan_path, 0))

        if not all_summaries:
            print("No results found to aggregate.")
            return None

        df = pd.DataFrame(all_summaries)
        out_file = os.path.join(self.base_path, f"summary_metrics_{self.timestamp}.csv")
        df.to_csv(out_file, index=False)
        print(f"Saved aggregated results to {out_file}")
        return df



def print_usage():
    print("Usage:")
    print("  1) Run a single fold (intended for SLURM job arrays):")
    print("     python hypotension_pipeline.py MODEL_ID SYNDECAN FOLD_ID FEATURE_MODE")
    print("       MODEL_ID     : 0..8")
    for mid, cfg in HypotensionClassifier.MODELS_CONFIG.items():
        print(f"                      {mid}: {cfg['name']}")
    print("       SYNDECAN     : 0 (without syndecan_1), 1 (with syndecan_1)")
    print("       FOLD_ID      : 1..10")
    print("       FEATURE_MODE : 0 nofeat | 1 pca | 2 fs_fclassif | 3 fs_mutual_info")
    print()
    print("  2) Ensemble analysis over saved fold predictions:")
    print("     python hypotension_pipeline.py ensemble SYNDECAN FEATURE_MODE [FEAT_DIM]")
    print()
    print("  3) Aggregate every fold result into a single CSV:")
    print("     python hypotension_pipeline.py aggregate")
    print()
    print("Examples:")
    print("  python hypotension_pipeline.py 0 1 3 0       # model=0, with syndecan_1, fold=3, nofeat")
    print("  python hypotension_pipeline.py ensemble 1 0  # ensemble, with syndecan_1, nofeat")
    print("  python hypotension_pipeline.py ensemble 0 2 20")
    print("  python hypotension_pipeline.py aggregate")
    print()
    print("Paths are taken from the HYPOTENSION_DATA and HYPOTENSION_OUTPUT")
    print("environment variables when set, otherwise from the repository defaults:")
    print(f"  data   : {DEFAULT_DATA_FILE}")
    print(f"  output : {DEFAULT_OUTPUT_PATH}")


if __name__ == "__main__":
    clf = HypotensionClassifier()
    DATA_FILE = DEFAULT_DATA_FILE

    if len(sys.argv) == 5 and sys.argv[1] not in ("ensemble", "aggregate"):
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

    elif len(sys.argv) >= 2 and sys.argv[1] == "ensemble":
        if len(sys.argv) < 4:
            print("Usage: python hypotension_pipeline.py ensemble SYNDECAN FEATURE_MODE [FEAT_DIM]")
            sys.exit(1)

        include_syndecan = bool(int(sys.argv[2]))
        feature_mode = int(sys.argv[3])
        feat_dim = int(sys.argv[4]) if len(sys.argv) >= 5 else None

        print("[MAIN] Running ensemble analysis:")
        print(f"       include_syndecan = {include_syndecan}")
        print(f"       feature_mode     = {feature_mode}")
        print(f"       feat_dim         = {feat_dim}")

        clf.analyze_ensembles(
            include_syndecan=include_syndecan,
            feature_mode=feature_mode,
            feat_dim=feat_dim,
        )

    elif len(sys.argv) >= 2 and sys.argv[1] == "aggregate":
        print("[MAIN] Aggregating all fold results into a CSV...")
        clf.aggregate_all_results()

    else:
        print("Unknown or missing arguments.\n")
        print_usage()
        sys.exit(1)
