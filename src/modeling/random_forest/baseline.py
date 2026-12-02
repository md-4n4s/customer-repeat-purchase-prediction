from sklearn.ensemble import RandomForestClassifier

from src.modeling.modules.baseline import (
    report_cross_validation,
    report_original_features,
)
from src.modeling.random_forest.model_setup import *

if __name__ == "__main__":

    model = create_model_pipeline(
        RandomForestClassifier(n_estimators=100, random_state=42),
        excluded_features,
        right_skewed_features,
        other_features,
    )

    report_cross_validation(
        selected_model=model,
        X_train=X_train,
        y_train=y_train,
        features=excluded_features,
        model_name="Random Forest",
        store_path="experiments/results.csv",
    )
    report_original_features(
        selected_model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        features=excluded_features,
        model_name="Random Forest",
        store_path="experiments/results.csv",
    )
