import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from src.modeling.train_test_split import split

df = pd.read_csv("../../data/features/features.csv")

X_train, X_val, X_test, y_train, y_val, y_test = split(df)

scores = mutual_info_classif(X_train, y_train, random_state=42)

feature_scores = pd.Series(scores, index=X_train.columns).sort_values(ascending=False)

print(feature_scores)

feature_scores.to_csv(
    "../../reports/mutual_information_scores.csv", header=["MI_Score"]
)
