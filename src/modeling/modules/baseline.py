from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.modeling.experiment_tracker import save_experiment
from src.modeling.cross_validation import evaluate_cv


def report_cross_validation(
    selected_model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    features: list[str],
    model_name: str,
    scaling: str = "StandardScaler",
    transformation: str = "log1p",
    store_path: str = "../../../reports/results.csv",
) -> None:

    cv_results = evaluate_cv(selected_model, X_train, y_train)

    results = {
        "model": f"{model_name} (Cross-validation)",
        "excluded_features": ",".join(features),
        "scaling": scaling,
        "transformation": transformation,
        "precision": cv_results["precision"],
        "recall": cv_results["recall"],
        "f1": cv_results["f1"],
        "accuracy": cv_results["accuracy"],
        "roc_auc": cv_results["roc_auc"],
    }

    save_experiment(results, store_path)


def report_original_features(
    selected_model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    features: list[str],
    model_name: str,
    scaling: str = "StandardScaler",
    transformation: str = "log1p",
    roc_auc: bool = True,
    store_path: str = "../../../reports/results.csv",
) -> None:

    selected_model.fit(X_train, y_train)

    y_predict = selected_model.predict(X_val)

    precision = precision_score(y_val, y_predict)
    recall = recall_score(y_val, y_predict)
    f1 = f1_score(y_val, y_predict)
    accuracy = accuracy_score(y_val, y_predict)
    if roc_auc:
        y_prob = selected_model.predict_proba(X_val)[:, 1]

        roc_auc_value = roc_auc_score(y_val, y_prob)
    else:
        roc_auc_value = None

    results = {
        "model": model_name,
        "excluded_features": ",".join(features),
        "scaling": scaling,
        "transformation": transformation,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "roc_auc": roc_auc_value,
    }

    save_experiment(results, store_path)
