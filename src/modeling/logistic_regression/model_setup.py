import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer

from src.modeling.train_test_split import split
from src.storage.config import FEATURES_DB_DIR
from src.storage.data_io import load_data

df = load_data(FEATURES_DB_DIR)

right_skewed_features = [
    "Total_Invoice",
    "Total_Quantity",
    "Total_Amount",
    "Unique_Products",
    "Mean_Products_Per_Invoice",
    "Mean_Quantity_Per_Invoice",
    "Mean_Amount_Per_Invoice",
    "Max_Quantity_Per_Invoice",
    "Max_Amount_Per_Invoice",
    "Unique_Purchase_Dates",
    "Range_Quantity",
]

other_features = [
    "Days_Since_Last_Purchase",
    "Unique_Purchase_Week_Days",
]

# during feature selection
excluded_features = []

if excluded_features:
    df = df.drop(columns=excluded_features)

X_train, X_val, X_test, y_train, y_val, y_test = split(df)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "log1p",
            Pipeline([
                ("log1p", FunctionTransformer(np.log1p)),
                ("scaler", StandardScaler()),
            ]),
            right_skewed_features
        ),
        (
            "scaler",
            StandardScaler(),
            other_features,
        ),
    ],
    remainder="passthrough",
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000)),
])
