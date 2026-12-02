from src.modeling.modules.model_setup import *
from src.modeling.train_test_split import split

# during feature selection
excluded_features = [
    "Unique_Purchase_Dates",
    "Max_Quantity_Per_Invoice",
    "Unique_Purchase_Week_Days",
    "Max_Amount_Per_Invoice",
    "Country_FRANCE",
    "Is_First_Purchase",
    "Mean_Quantity_Per_Invoice",
    "Total_Quantity",
    "Country_OTHERS",
]

if excluded_features:
    df = df.drop(columns=excluded_features)

X_train, X_val, X_test, y_train, y_val, y_test = split(df)
