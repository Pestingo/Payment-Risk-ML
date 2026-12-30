"""Fictional, seeded payment events. No real customer/bank data is used."""
from __future__ import annotations
import numpy as np
import pandas as pd

NUMERIC_FEATURES = ["amount_zar", "account_age_days", "prior_payments_24h",
                    "prior_declines_7d", "hour", "new_device", "region_mismatch"]
CATEGORICAL_FEATURES = ["channel", "merchant_category"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "simulated_fraud"


def generate_events(n: int = 18_000, seed: int = 2027) -> pd.DataFrame:
    """Construct independent hypothetical events, ordered in time.

    Prior-activity values are simulated pre-event snapshots, not computed from
    real histories. Labels are Bernoulli draws from an illustrative risk equation.
    """
    if n < 100:
        raise ValueError("At least 100 events are needed.")
    rng = np.random.default_rng(seed)
    offset = np.sort(rng.uniform(0, 180 * 24 * 60, size=n))
    ts = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(offset, unit="min")
    amount = np.clip(rng.lognormal(np.log(380), 1.15, n), 5, 40_000).round(2)
    age = np.maximum(1, rng.gamma(2.1, 380, n).astype(int))
    payments = rng.poisson(2.1, n) + rng.binomial(1, .09, n) * rng.integers(4, 13, n)
    declines = rng.poisson(.36, n)
    device = rng.binomial(1, .15, n)
    region = rng.binomial(1, .085, n)
    channel = rng.choice(["mobile", "web", "pos"], n, p=[.48, .30, .22])
    merchant = rng.choice(["retail", "food", "travel", "digital", "utilities"], n,
                          p=[.32, .24, .13, .19, .12])
    hour = ts.hour
    # Overlap remains substantial: labels are stochastic, not a deterministic rule.
    # Later months have a modest simulated prior shift (not a real fraud pattern).
    late = offset >= 120 * 24 * 60
    risk = (-4.78 + .79 * np.log1p(amount / 500) + .68 * (age < 90)
            + .115 * payments + .29 * declines + .91 * device + .70 * region
            + .42 * ((hour <= 4) | (hour >= 23)) + .35 * (channel == "web")
            + .32 * (merchant == "digital") + 1.03 * (device * region)
            + .91 * ((payments >= 8) & (declines >= 2)) + .25 * late
            + rng.normal(0, .65, n))
    prob = 1.0 / (1.0 + np.exp(-risk))
    labels = rng.binomial(1, prob)
    return pd.DataFrame({"event_id": [f"SIM-{i:06d}" for i in range(n)],
                         "event_time_utc": ts, "amount_zar": amount,
                         "account_age_days": age, "prior_payments_24h": payments,
                         "prior_declines_7d": declines, "hour": hour,
                         "new_device": device, "region_mismatch": region,
                         "channel": channel, "merchant_category": merchant,
                         TARGET: labels})


def temporal_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Earlier training months; next month validation; later test months."""
    train_cut, test_cut = pd.Timestamp("2026-05-01", tz="UTC"), pd.Timestamp("2026-06-01", tz="UTC")
    t = df["event_time_utc"]
    split = {"train": df.loc[t < train_cut].copy(),
             "validation": df.loc[(t >= train_cut) & (t < test_cut)].copy(),
             "test": df.loc[t >= test_cut].copy()}
    if any(x.empty or x[TARGET].nunique() != 2 for x in split.values()):
        raise ValueError("Every split must be populated and contain both labels.")
    return split
