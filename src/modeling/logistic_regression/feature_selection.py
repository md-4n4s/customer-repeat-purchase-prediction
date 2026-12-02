from sklearn.linear_model import LogisticRegression

from src.modeling.logistic_regression.model_setup import *
from src.modeling.modules.feature_selection import try_features

if __name__ == "__main__":
    try_features(
        estimator=LogisticRegression(max_iter=1000),
        excluded_features=excluded_features,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        model_name="Logistic Regression",
        store_path="experiments/results.csv",
    )
