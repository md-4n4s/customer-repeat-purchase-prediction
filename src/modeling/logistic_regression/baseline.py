from sklearn.linear_model import LogisticRegression

from src.modeling.logistic_regression.model_setup import *
from src.modeling.modules.baseline import (
    report_cross_validation,
    report_original_features
)

if __name__ == "__main__":

    model = create_model_pipeline(
        LogisticRegression(max_iter=1000),
        excluded_features,
        right_skewed_features,
        other_features,
    )

    report_cross_validation(
        selected_model=model,
        X_train=X_train,
        y_train=y_train,
        features=excluded_features,
        model_name="Logistic Regression",
        store_path="logistic_regression/experiments/results.csv",
    )
    report_original_features(
        selected_model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        features=excluded_features,
        model_name="Logistic Regression",
        store_path="logistic_regression/experiments/results.csv",
    )
