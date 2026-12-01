import pandas as pd
from sklearn.model_selection import train_test_split


def split(df: pd.DataFrame) -> tuple:
    X = df.drop(columns=["Target"])
    y = df["Target"]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.1, random_state=42, stratify=y
    )

    relative_val_size = 0.1 / (1 - 0.1)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_val_size,
        random_state=42,
        stratify=y_temp,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test
