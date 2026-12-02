from sklearn.ensemble import RandomForestClassifier

from src.modeling.modules.baseline import (
    report_cross_validation,
    report_original_features,
)
from src.modeling.random_forest.model_setup import *

if __name__ == "__main__":

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        bootstrap=True,
        random_state=42,
        n_jobs=-1,
        max_features="sqrt",
    )

    report_cross_validation(
        selected_model=model,
        X_train=X_train,
        y_train=y_train,
        features=excluded_features,
        model_name="Random Forest",
        store_path="experiments/results.csv",
        scaling="None",
        transformation="None",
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
        scaling="None",
        transformation="None",
    )
