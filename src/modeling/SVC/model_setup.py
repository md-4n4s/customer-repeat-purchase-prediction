from src.modeling.modules.model_setup import *
from src.modeling.train_test_split import split

# during feature selection
excluded_features = [
    "Days_Since_Last_Purchase",
    "Mean_Quantity_Per_Invoice",
    "Total_Invoice",
    "Mode_Week_Day_Mon_Tue_Wed",
    "Total_Quantity",
]

if excluded_features:
    df = df.drop(columns=excluded_features)

X_train, X_val, X_test, y_train, y_val, y_test = split(df)
