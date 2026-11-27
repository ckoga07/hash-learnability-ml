"""
Main experimental pipeline for CSCI 581 final project:
  - Evaluates 5 classifiers across 3 Tiers x 3 Input Distributions (9 settings)
  - Uses 80/20 stratified split + 5-fold Stratified CV on the dev split
  - Saves metrics, confusion matrices, SHAP values, and feature matrices to results/
"""

import os
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import shap
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from features import extract_feature_matrix
from hashes import build_dataset

RESULTS_DIR = "results"
TIERS = ["tier1", "tier2", "tier3"]
INPUT_TYPES = ["random", "password", "sequential"]
N_PER_CLASS = 2000  # 6,000 samples per (tier, input_type) dataset
RANDOM_STATE = 42


def get_models() -> Dict[str, object]:
    """Return dictionary of models with leak-free preprocessing pipelines."""
    return {
        "Baseline (Dummy)": DummyClassifier(strategy="stratified", random_state=RANDOM_STATE),
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "MLP": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(64, 32),
                        max_iter=300,
                        early_stopping=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def compute_shap_mean_abs(model, X_sample: pd.DataFrame) -> np.ndarray:
    """Compute mean absolute SHAP value per feature across samples and classes."""
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_sample)

    # Handle both shap output formats:
    # - list of (n_samples, n_features) arrays (older shap)
    # - single (n_samples, n_features, n_classes) ndarray (shap >= 0.45)
    if isinstance(shap_vals, list):
        stacked = np.stack([np.abs(sv) for sv in shap_vals], axis=-1)
    else:
        stacked = np.abs(np.asarray(shap_vals))

    if stacked.ndim == 3:
        # Mean over samples (axis=0) and classes (axis=2) -> shape (n_features,)
        return stacked.mean(axis=(0, 2))
    return stacked.mean(axis=0)


def run_all_experiments() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    start_all = time.time()

    metrics_rows: List[Dict[str, object]] = []
    cm_store: Dict[str, np.ndarray] = {}
    shap_store: Dict[str, np.ndarray] = {}
    embed_store: Dict[str, np.ndarray] = {}

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for tier in TIERS:
        for input_type in INPUT_TYPES:
            t0 = time.time()
            print(f"\n>>> Running {tier.upper()} | input={input_type} ...")

            df = build_dataset(
                tier=tier,
                input_type=input_type,
                n_per_class=N_PER_CLASS,
                seed=RANDOM_STATE,
            )
            X = extract_feature_matrix(df["hash"])
            le = LabelEncoder()
            y = le.fit_transform(df["label"])
            class_names = le.classes_
            feature_names = np.array(X.columns.tolist())

            # 80/20 stratified train/test split
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
            )

            # Save subset of features for 2D PCA/t-SNE visualization (password inputs)
            if input_type == "password":
                embed_store[f"{tier}_X"] = X_test.values
                embed_store[f"{tier}_y"] = y_test
                embed_store[f"{tier}_classes"] = class_names
                embed_store["feature_names"] = feature_names

            models = get_models()
            fitted_rf = None

            for model_name, model in models.items():
                cv_scores = cross_val_score(
                    model, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1
                )

                model.fit(X_train, y_train)
                train_pred = model.predict(X_train)
                test_pred = model.predict(X_test)

                train_acc = accuracy_score(y_train, train_pred)
                test_acc = accuracy_score(y_test, test_pred)
                test_f1 = f1_score(y_test, test_pred, average="macro")

                metrics_rows.append(
                    {
                        "tier": tier,
                        "input_type": input_type,
                        "model": model_name,
                        "cv_acc_mean": float(np.mean(cv_scores)),
                        "cv_acc_std": float(np.std(cv_scores)),
                        "train_acc": float(train_acc),
                        "test_acc": float(test_acc),
                        "test_macro_f1": float(test_f1),
                    }
                )

                print(
                    f"  {model_name:<20} | CV={np.mean(cv_scores):.4f}±{np.std(cv_scores):.4f} "
                    f"| Train={train_acc:.4f} | Test={test_acc:.4f} | F1={test_f1:.4f}"
                )

                if model_name == "Random Forest":
                    fitted_rf = model
                if model_name == "XGBoost":
                    cm = confusion_matrix(y_test, test_pred)
                    cm_store[f"{tier}_{input_type}_cm"] = cm
                    cm_store[f"{tier}_{input_type}_classes"] = class_names

            # Compute SHAP importance on Random Forest (reliable across all shap/xgb versions)
            if input_type == "password" and fitted_rf is not None:
                rng = np.random.default_rng(RANDOM_STATE)
                sample_idx = rng.choice(len(X_test), size=min(300, len(X_test)), replace=False)
                X_shap_sample = X_test.iloc[sample_idx]
                mean_abs_shap = compute_shap_mean_abs(fitted_rf, X_shap_sample)
                shap_store[f"{tier}_mean_abs_shap"] = mean_abs_shap
                shap_store["feature_names"] = feature_names

            print(f"    Finished {tier}/{input_type} in {time.time() - t0:.1f}s")

    # Save all outputs
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = os.path.join(RESULTS_DIR, "metrics.csv")
    metrics_df.to_csv(metrics_path, index=False)

    np.savez(os.path.join(RESULTS_DIR, "confusion_matrices.npz"), **cm_store)
    np.savez(os.path.join(RESULTS_DIR, "shap_importance.npz"), **shap_store)
    np.savez(os.path.join(RESULTS_DIR, "embeddings_data.npz"), **embed_store)

    print(f"\nAll experiments finished in {time.time() - start_all:.1f}s!")
    print(f"Saved metrics to: {metrics_path}")

    print("\n=== Summary Table: Test Accuracy (XGBoost vs Random Forest vs Baseline) ===")
    pivot = metrics_df[
        metrics_df["model"].isin(["Baseline (Dummy)", "Random Forest", "XGBoost"])
    ].pivot_table(index=["tier", "input_type"], columns="model", values="test_acc")
    print(pivot.round(4))


if __name__ == "__main__":
    run_all_experiments()