from src.modeling.modules.model_setup import *
from src.modeling.train_test_split import split

# during feature selection
excluded_features = []

if excluded_features:
    df = df.drop(columns=excluded_features)

X_train, X_val, X_test, y_train, y_val, y_test = split(df)
