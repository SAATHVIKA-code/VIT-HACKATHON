import pandas as pd
import numpy as np
import xgboost as xgb
import shap


def apply_dynamic_freeze_policy(df):
    """
    Handles both Pre-Settlement Interception (<= 60 mins) and
    Post-Transaction 24-Hour Layering Debit Freeze (> 60 mins up to 24h).
    """
    actions, freeze_orders = [], []

    for _, row in df.iterrows():
        risk = row.get('risk_score', 0)
        is_vel = row.get('is_velocity_laundering', 0)
        mins = row.get('laundering_window_mins', -1)
        is_mule = row.get('is_mule_collector', 0)
        is_pass = row.get('is_pass_through_mule', 0)
        sender = row.get('sender_id', 'unknown')
        receiver = row.get('receiver_id', 'unknown')

        # 1. Pre-Settlement Action (Real-time payment gate)
        if risk >= 75 or (is_vel == 1 and mins != -1 and mins <= 60):
            actions.append("BLOCK_PRE_SETTLEMENT (Intercepted Before Transfer)")
        elif risk >= 45:
            actions.append("STEP_UP_AUTH (2FA / Cooling Hold)")
        else:
            actions.append("ALLOW_SETTLEMENT")

        # 2. Post-Transaction Freeze & Lien Action (Catches up to 24h slow layering)
        if is_vel == 1 and mins != -1 and mins <= 60:
            freeze_orders.append(
                f"IMMEDIATE_DEBIT_FREEZE: Lock {sender} & {receiver} ({mins}m rapid burst)"
            )
        elif is_vel == 1 and mins != -1 and mins <= 1440:  # 1 hour to 24 hours
            hrs = round(mins / 60.0, 1)
            freeze_orders.append(
                f"POST_TX_LIEN_FREEZE (24H Window): Freeze {sender} & {receiver} (Layered in {hrs}h)"
            )
        elif is_pass == 1 or (is_mule == 1 and risk >= 70):
            freeze_orders.append(f"POST_TX_DEBIT_FREEZE: Lock Mule Hub {receiver}")
        else:
            freeze_orders.append("NO_FREEZE")

    df['settlement_action'] = actions
    df['account_freeze_status'] = freeze_orders
    return df


def run_risk_engine(input_csv="step5_network_output.csv", output_csv="final_scored_alerts.csv"):
    df = pd.read_csv(input_csv)

    # Ensure all expected behavioral + network features exist (safe fallback if testing standalone)
    feature_cols = [
        'amount',
        'personal_zscore',
        'is_trusted_contact',
        'receiver_unique_senders',
        'sender_unique_receivers',
        'sender_stranger_receivers',
        'is_mule_collector',
        'is_fanout_splitter',
        'is_pass_through_mule',
        'is_velocity_laundering'
    ]

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    X = df[feature_cols].fillna(0)

    # Synthetic bootstrap target if ground-truth 'is_fraud' is absent
    if 'is_fraud' in df.columns:
        y = df['is_fraud']
    else:
        y = (
            (df['is_velocity_laundering'] == 1) |
            (df['is_pass_through_mule'] == 1) |
            (df['is_mule_collector'] == 1) |
            ((df['is_fanout_splitter'] == 1) & (df['is_trusted_contact'] == 0) & (df['amount'] >= 10000)) |
            ((df['personal_zscore'] >= 3.0) & (df['is_trusted_contact'] == 0))
        ).astype(int)

    # Train XGBoost Classifier
    model = xgb.XGBClassifier(
        n_estimators=60,
        max_depth=3,
        learning_rate=0.1,
        eval_metric='logloss',
        random_state=42
    )

    if y.nunique() < 2:
        # Fallback if all rows in a tiny test sample belong to one class
        risk_probs = np.where(y == 1, 0.92, 0.08)
        explanations = ["Rule-assisted fallback score (single-class sample)"] * len(df)
    else:
        model.fit(X, y)
        risk_probs = model.predict_proba(X)[:, 1]

        # SHAP Explainability
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
        explanations = []
        for i in range(len(df)):
            row_shap = dict(zip(feature_cols, shap_values[i]))
            top_reasons = sorted(row_shap.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
            reason_str = ", ".join([f"{k} ({v:+.2f})" for k, v in top_reasons])
            explanations.append(reason_str)

    df['risk_probability'] = np.round(risk_probs, 4)
    df['risk_score'] = np.round(risk_probs * 100, 1)

    # Cost-Based Prioritization (Expected Financial Loss Exposure)
    df['priority_exposure'] = np.round(df['risk_probability'] * df['amount'], 2)
    df['shap_explanation'] = explanations

    # Apply Pre-Settlement + 24-Hour Post-Transaction Freeze Policy
    df = apply_dynamic_freeze_policy(df)

    # Sort by highest financial risk exposure first for SOC investigators
    df = df.sort_values(by=['risk_score', 'priority_exposure'], ascending=False).reset_index(drop=True)

    df.to_csv(output_csv, index=False)
    print(f"Risk Engine complete! Saved {len(df)} prioritized alerts to {output_csv}")
    return df


if __name__ == "__main__":
    scored = run_risk_engine("step5_network_output.csv", "final_scored_alerts.csv")
    cols_to_show = [
        'transaction_id', 'sender_id', 'receiver_id', 'amount',
        'risk_score', 'priority_exposure', 'settlement_action', 'account_freeze_status'
    ]
    print(scored[cols_to_show].to_string(index=False))