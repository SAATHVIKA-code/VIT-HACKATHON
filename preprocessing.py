

import pandas as pd

from src.behaviour import calculate_customer_profiles
from src.adaptive import calculate_adaptive_risk


MODEL_FEATURES = [
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "amount_deviation",
    "frequency_deviation",
    "history_confidence",
    "adaptive_amount_deviation"
]


def preprocess_data(file_path, sample_size=None):

    # Load dataset or a smaller sample
    if sample_size:
        df = pd.read_csv(file_path, nrows=sample_size)
    else:
        df = pd.read_csv(file_path)

    print(f"Loaded {len(df):,} transactions.")

    # Generate behavioural features
    df = calculate_customer_profiles(df)

    print("Customer behaviour profiles calculated.")

    # Generate adaptive features
    df = calculate_adaptive_risk(df)

    print("Adaptive risk features calculated.")

    return df


def get_model_data(df):

    # Select ML features
    X = df[MODEL_FEATURES].copy()

    # Handle missing and infinite values
    X = X.replace([float("inf"), float("-inf")], 0)
    X = X.fillna(0)

    # Keep fraud labels separate
    y = df["isFraud"]

    return X, y
