from sklearn.svm import SVC

from src.modeling.modules.feature_selection import try_features
from src.modeling.SVC.model_setup import *

if __name__ == "__main__":
    try_features(
        estimator=SVC(C=10, kernel="rbf", gamma="scale", random_state=42),
        excluded_features=excluded_features,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        model_name="SVC",
        store_path="experiments/results.csv",
        roc_auc=False,
    )
