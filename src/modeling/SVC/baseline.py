from sklearn.svm import SVC

from src.modeling.modules.baseline import (
    report_cross_validation,
    report_original_features,
)
from src.modeling.SVC.model_setup import *

if __name__ == "__main__":

    model = create_model_pipeline(
        SVC(C=10, kernel="rbf", gamma="scale", random_state=42),
        excluded_features,
        right_skewed_features,
        other_features,
    )

    report_cross_validation(
        selected_model=model,
        X_train=X_train,
        y_train=y_train,
        features=excluded_features,
        model_name="SVC",
        store_path="experiments/results.csv",
    )
    report_original_features(
        selected_model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        features=excluded_features,
        model_name="SVC",
        store_path="experiments/results.csv",
        roc_auc=False,
    )
