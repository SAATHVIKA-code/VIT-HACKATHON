"""Step 1: simulated UPI-style transactions. All data here is synthetic."""
import argparse
import os

import numpy as np
import pandas as pd

DAYS = 60


def generate(seed=42, n_customers=500):
    r = np.random.default_rng(seed)
    rows = []
    people = [f"user{i}@ok" for i in range(n_customers)]
    shops = [f"shop{i}@ok" for i in range(40)]

    def add(day, sender, receiver, amount, fraud, scenario):
        t = day * 86400 + int(r.integers(0, 86400)) if day == int(day) else int(day * 86400)
        rows.append((t, sender, receiver, round(float(max(amount, 1)), 2), fraud, scenario))

    typical = {p: float(r.lognormal(6.2, 0.7)) for p in people}

    # Normal life, including legitimate oddities
    for p in people:
        contacts = list(r.choice(people, 4)) + list(r.choice(shops, 4))
        landlord = f"landlord{int(r.integers(0, 150))}@ok"
        for day in range(DAYS):
            for _ in range(r.poisson(0.7)):
                new = r.random() < 0.05
                to = r.choice(people + shops) if new else r.choice(contacts)
                add(day, p, to, typical[p] * r.lognormal(0, 0.5), 0, "new_payee" if new else "normal")
            if day % 30 == 2:
                add(day, p, landlord, typical[p] * 18 * r.uniform(0.97, 1.03), 0, "rent")
            if r.random() < 0.006:
                add(day, p, r.choice(shops), typical[p] * r.uniform(8, 30), 0, "big_purchase")

    # Legitimate collectors: many senders, money stays put
    for k in range(8):
        day = int(r.integers(5, DAYS - 1))
        for p in r.choice(people, 15, replace=False):
            add(day, p, f"event{k}@ok", typical[p] * r.uniform(1, 4), 0, "group_collection")

    # Mule rings: several victims -> new mule -> quick onward transfer
    for k in range(45):
        start = r.uniform(3, DAYS - 1)
        mule, boss = f"acct{seed}x{k}@ok", f"acct{seed}y{k % 12}@ok"
        subtle = r.random() < 0.35
        total, when = 0.0, start
        for p in r.choice(people, int(r.integers(4, 10)), replace=False):
            when += r.uniform(0.005, 0.05)
            amt = typical[p] * (r.uniform(0.8, 2) if subtle else r.uniform(4, 20))
            total += amt
            add(when, p, mule, amt, 1, "mule_subtle" if subtle else "mule_large")
            if r.random() < 0.5:
                when += 0.01
                add(when, mule, boss, total * 0.9, 1, "mule_forward")
                total *= 0.1

    # Account takeover: burst of large payments to a new account
    for k in range(60):
        p = r.choice(people)
        start = r.uniform(3, DAYS - 1)
        to = f"acct{seed}z{k}@ok"
        for j in range(int(r.integers(1, 4))):
            add(start + j * 0.003, p, to, typical[p] * r.uniform(5, 25), 1, "takeover")

    df = pd.DataFrame(rows, columns=["seconds", "sender_id", "receiver_id", "amount", "is_fraud", "scenario"])
    df = df[df["seconds"] < DAYS * 86400].sort_values("seconds", kind="stable").reset_index(drop=True)
    df.insert(0, "transaction_id", [f"T{i:06d}" for i in range(len(df))])
    df.insert(1, "timestamp", pd.Timestamp("2026-01-01") + pd.to_timedelta(df.pop("seconds"), unit="s"))
    return df


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--out", default="data/transactions.csv")
    args = a.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    d = generate(args.seed)
    d.to_csv(args.out, index=False)
    print(f"{len(d):,} simulated transactions, {d.is_fraud.sum()} fraud -> {args.out}")
