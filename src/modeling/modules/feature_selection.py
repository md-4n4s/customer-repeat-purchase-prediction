from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.modeling.experiment_tracker import save_experiment
from src.modeling.modules.model_setup import (
    create_model_pipeline,
    other_features,
    right_skewed_features,
)


def try_features(
    estimator: Any,
    excluded_features: list[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    model_name: str,
    scaling: str = "StandardScaler",
    transformation: str = "log1p",
    roc_auc: bool = True,
    store_path: str = "../../../reports/results.csv",
) -> None:

    original_excluded = excluded_features.copy()

    for feature in X_train.columns:

        current_excluded = original_excluded + [feature]

        if scaling != "None" and transformation != "None":
            model = create_model_pipeline(
                estimator,
                current_excluded,
                right_skewed_features,
                other_features,
            )
        else:
            model = estimator

        X_train_temp = X_train.drop(columns=current_excluded, errors="ignore")
        X_val_temp = X_val.drop(columns=current_excluded, errors="ignore")

        model.fit(X_train_temp, y_train)

        y_predict = model.predict(X_val_temp)

        precision = precision_score(y_val, y_predict)
        recall = recall_score(y_val, y_predict)
        f1 = f1_score(y_val, y_predict)
        accuracy = accuracy_score(y_val, y_predict)

        if roc_auc:
            y_prob = model.predict_proba(X_val_temp)[:, 1]

            roc_auc_value = roc_auc_score(y_val, y_prob)
        else:
            roc_auc_value = None

        results = {
            "model": model_name,
            "excluded_features": ",".join(current_excluded),
            "scaling": scaling,
            "transformation": transformation,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": accuracy,
            "roc_auc": roc_auc_value,
        }

        save_experiment(results, store_path)
