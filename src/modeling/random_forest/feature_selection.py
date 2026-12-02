from sklearn.ensemble import RandomForestClassifier

from src.modeling.modules.feature_selection import try_features
from src.modeling.random_forest.model_setup import *

if __name__ == "__main__":
    try_features(
        estimator=RandomForestClassifier(n_estimators=100, random_state=42),
        excluded_features=excluded_features,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        model_name="Random Forest",
        store_path="experiments/results.csv",
        scaling="None",
        transformation="None",
    )
