from src.modeling.train_test_split import split
from src.modeling.modules.model_setup import *

# during feature selection
excluded_features = [
    "Mode_Week_Day_Mon_Tue_Wed",
    "Mean_Amount_Per_Invoice",
    "Country_FRANCE",
    "Range_Quantity",
]

if excluded_features:
    df = df.drop(columns=excluded_features)

X_train, X_val, X_test, y_train, y_val, y_test = split(df)
