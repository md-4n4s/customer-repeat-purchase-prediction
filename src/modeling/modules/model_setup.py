from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.storage import FEATURES_DB_DIR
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


def create_preprocessor(
    excluded_features: list[str],
    transformation_features: list[str],
    scaling_features: list[str],
) -> ColumnTransformer:

    transformation_features = [
        col for col in transformation_features if col not in excluded_features
    ]

    scaling_features = [col for col in scaling_features if col not in excluded_features]

    return ColumnTransformer(
        transformers=[
            (
                "log1p",
                Pipeline(
                    [
                        ("log1p", FunctionTransformer(np.log1p)),
                        ("scaler", StandardScaler()),
                    ]
                ),
                transformation_features,
            ),
            ("scaler", StandardScaler(), scaling_features),
        ],
        remainder="passthrough",
    )


def create_model_pipeline(
    estimator: Any,
    excluded_features: list[str],
    transformation_features: list[str],
    scaling_features: list[str],
) -> Pipeline:

    preprocessor = create_preprocessor(
        excluded_features, transformation_features, scaling_features
    )

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )
