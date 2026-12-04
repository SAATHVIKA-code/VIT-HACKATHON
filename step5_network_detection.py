import pandas as pd
import networkx as nx


def detect_dynamic_velocity_laundering(df, max_window_hours=24):
    """
    Dynamically detects multi-sender collection + rapid outflow across
    any time span up to 24 hours (catches 30m, 1h, and slow 24h layering).
    """
    if 'timestamp' not in df.columns:
        df['is_velocity_laundering'] = 0
        df['laundering_window_mins'] = -1
        df['velocity_tier'] = 'NONE'
        return df

    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.sort_values('timestamp').reset_index(drop=True)

    vel_flags, mins_list, tiers = [], [], []

    for _, row in df.iterrows():
        account = row['sender_id']
        out_time = row['timestamp']

        if pd.isna(out_time):
            vel_flags.append(0)
            mins_list.append(-1)
            tiers.append('NONE')
            continue

        # Dynamic lookback up to max_window_hours (e.g., 24 hours)
        window_start = out_time - pd.Timedelta(hours=max_window_hours)
        recent_inflows = df[
            (df['receiver_id'] == account) &
            (df['timestamp'] >= window_start) &
            (df['timestamp'] <= out_time)
        ]

        unique_in_senders = recent_inflows['sender_id'].nunique()
        total_in_amount = recent_inflows['amount'].sum()

        # Trigger if 2+ senders deposited AND >= 65% of pooled funds are drained out
        if unique_in_senders >= 2 and total_in_amount > 0 and (row['amount'] >= 0.65 * total_in_amount):
            first_in = recent_inflows['timestamp'].min()
            elapsed_mins = round((out_time - first_in).total_seconds() / 60.0, 1)

            vel_flags.append(1)
            mins_list.append(elapsed_mins)

            if elapsed_mins <= 60:
                tiers.append("CRITICAL_1H (Pre-Settlement Block)")
            elif elapsed_mins <= 360:
                tiers.append("HIGH_6H (Post-Tx Immediate Freeze)")
            else:
                tiers.append("MEDIUM_24H (Post-Tx Lien & Audit)")
        else:
            vel_flags.append(0)
            mins_list.append(-1)
            tiers.append('NONE')

    df['is_velocity_laundering'] = vel_flags
    df['laundering_window_mins'] = mins_list
    df['velocity_tier'] = tiers
    return df


def run_network_detection(input_csv, output_csv="step5_network_output.csv", mule_threshold=5, max_window_hours=24):
    df = pd.read_csv(input_csv)

    # 1. Trusted Repeat Contact Check (Sender -> Receiver history)
    df['pair_tx_count'] = df.groupby(['sender_id', 'receiver_id']).cumcount()
    df['is_trusted_contact'] = (df['pair_tx_count'] >= 1).astype(int)

    # 2. Build Directed Transaction Graph using NetworkX
    G = nx.DiGraph()
    G.add_edges_from(zip(df['sender_id'], df['receiver_id']))

    # How many unique people send money into each receiver (In-Degree)
    in_degrees = dict(G.in_degree())
    # How many unique people each sender transfers money to (Out-Degree)
    out_degrees = dict(G.out_degree())

    df['receiver_unique_senders'] = df['receiver_id'].map(in_degrees).fillna(0).astype(int)
    df['sender_unique_receivers'] = df['sender_id'].map(out_degrees).fillna(0).astype(int)

    # 3. Mule Ring, Fan-Out Splitting & Intermediate Pass-Through Flags
    # Collector mule: many unrelated senders sending to 1 receiver
    df['is_mule_collector'] = (df['receiver_unique_senders'] >= mule_threshold).astype(int)

    # Fan-out splitter: count ONLY non-trusted (stranger) receivers so salary splits to friends aren't flagged
    stranger_df = df[df['is_trusted_contact'] == 0]
    stranger_out_degrees = stranger_df.groupby('sender_id')['receiver_id'].nunique().to_dict()
    df['sender_stranger_receivers'] = df['sender_id'].map(stranger_out_degrees).fillna(0).astype(int)
    df['is_fanout_splitter'] = (df['sender_stranger_receivers'] > 1).astype(int)

    # Pass-through mule: sender collected from 2+ people AND is now forwarding out (>= 1)
    sender_in_deg = df['sender_id'].map(in_degrees).fillna(0).astype(int)
    sender_out_deg = df['sender_id'].map(out_degrees).fillna(0).astype(int)
    df['is_pass_through_mule'] = (
        (sender_in_deg >= 2) & (sender_out_deg >= 1)
    ).astype(int)

    # 4. Dynamic 24-Hour Velocity & Layering Window Check
    df = detect_dynamic_velocity_laundering(df, max_window_hours=max_window_hours)

    df.to_csv(output_csv, index=False)
    print(f"Network Detection complete! Saved {len(df)} rows to {output_csv}")
    return df


if __name__ == "__main__":
    # Sample test data with timestamps to verify Network + Velocity Detection right now
    test_df = pd.DataFrame({
        'transaction_id': ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8'],
        'timestamp': [
            '2026-12-04 19:00:00', '2026-12-04 19:05:00',
            '2026-12-04 19:30:00', '2026-12-04 19:31:00',
            '2026-12-04 19:32:00', '2026-12-04 19:33:00',
            '2026-12-04 19:34:00', '2026-12-04 19:36:00'
        ],
        'sender_id': ['arun@ok', 'arun@ok', 'v1@ok', 'v2@ok', 'v3@ok', 'v4@ok', 'v5@ok', 'mule_hub@ok'],
        'receiver_id': ['mom@ok', 'mom@ok', 'mule_hub@ok', 'mule_hub@ok', 'mule_hub@ok', 'mule_hub@ok', 'mule_hub@ok', 'kingpin@ok'],
        'amount': [500, 12000, 3000, 3500, 2800, 4000, 3200, 16000]
    })
    test_df.to_csv("test_network_input.csv", index=False)

    res = run_network_detection("test_network_input.csv", mule_threshold=5)
    print(res[['transaction_id', 'sender_id', 'receiver_id', 'is_mule_collector', 'is_fanout_splitter', 'is_pass_through_mule', 'is_velocity_laundering', 'velocity_tier']])