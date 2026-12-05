


import numpy as np
import pandas as pd


def calculate_customer_profiles(df):

    df = df.sort_values("step", kind="stable").copy()
    df = df.reset_index(drop=True)

    # Build one record per customer per hour
    hourly = (
        df.groupby(["nameOrig", "step"], sort=False)
        .agg(
            transactions_this_hour=("amount", "size"),
            hourly_amount_sum=("amount", "sum")
        )
        .reset_index()
    )

    # Ensure each customer's hours are chronological
    hourly = hourly.sort_values(
        ["nameOrig", "step"], kind="stable"
    ).reset_index(drop=True)

    grouped = hourly.groupby("nameOrig", sort=False)

    # Calculate history using PREVIOUS HOURS ONLY
    hourly["previous_transactions"] = (
        grouped["transactions_this_hour"].cumsum()
        - hourly["transactions_this_hour"]
    )

    hourly["previous_amount_sum"] = (
        grouped["hourly_amount_sum"].cumsum()
        - hourly["hourly_amount_sum"]
    )

    hourly["previous_avg_amount"] = (
        hourly["previous_amount_sum"]
        / hourly["previous_transactions"].replace(0, float("nan"))
    )

    # Historical average number of transactions per active hour
    hourly["previous_hourly_avg"] = (
        grouped["transactions_this_hour"]
        .transform(lambda x: x.shift(1).expanding().mean())
    )

    # Current-hour frequency deviation is retained for compatibility,
    # but will NOT be used as an ML prediction feature.
    hourly["frequency_deviation"] = (
        hourly["transactions_this_hour"]
        / hourly["previous_hourly_avg"].replace(0, float("nan"))
    ).fillna(0)

    # Attach historical features to every transaction
    df["_original_order"] = range(len(df))

    df = df.merge(
        hourly,
        on=["nameOrig", "step"],
        how="left",
        sort=False,
        validate="many_to_one"
    )

    df = (
        df.sort_values("_original_order", kind="stable")
        .drop(columns="_original_order")
        .reset_index(drop=True)
    )

    # Compare current transaction with history from previous hours
    df["amount_deviation"] = (
        df["amount"]
        / df["previous_avg_amount"].replace(0, float("nan"))
    ).fillna(0)

    return df


# ---- Step 3: personal baseline for the simulated UPI data ----

def add_personal_features(df):
    """Compare each payment with the sender's EARLIER payments only."""
    df = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    log_amt = np.log(df["amount"])
    g = log_amt.groupby(df["sender_id"])

    df["history_count"] = g.cumcount()
    df["personal_mean"] = g.transform(lambda x: x.shift(1).expanding().mean())
    df["personal_std"] = g.transform(lambda x: x.shift(1).expanding().std())

    # With little or no history, lean on what everyone did BEFORE this payment
    past_mean = log_amt.shift(1).expanding().mean().fillna(log_amt.iloc[0])
    past_std = log_amt.shift(1).expanding().std().fillna(1.0)
    weight = (df["history_count"] / 10).clip(upper=1)
    mean = weight * df["personal_mean"].fillna(past_mean) + (1 - weight) * past_mean
    std = weight * df["personal_std"].fillna(past_std) + (1 - weight) * past_std

    df["personal_zscore"] = (log_amt - mean) / std.clip(lower=0.3)
    return df.drop(columns=["personal_mean", "personal_std"])
