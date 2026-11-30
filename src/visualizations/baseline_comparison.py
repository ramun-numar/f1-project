from io import BytesIO

import numpy as np
import pandas as pd


N_BOOTSTRAPS = 20_000
BLOCK_LENGTH = 3
RANDOM_SEED = 13


def bootstrap_gain(races, block_length):
    # resample paired race errors in consecutive blocks within each season
    rng = np.random.default_rng(RANDOM_SEED)
    totals = np.zeros(N_BOOTSTRAPS)

    for _, season in races.groupby("year"):
        gains = (season["baseline_mae"] - season["model_mae"]).to_numpy()
        n = len(gains)
        starts = rng.integers(0, n, size=(N_BOOTSTRAPS, int(np.ceil(n / block_length))))
        indices = (starts[:, :, None] + np.arange(block_length)) % n
        indices = indices.reshape(N_BOOTSTRAPS, -1)[:, :n]
        totals += gains[indices].sum(axis=1)

    return totals / len(races)


def compare_baselines(csv_bytes):
    data = pd.read_csv(BytesIO(csv_bytes))
    data = data.loc[data["year"].between(2025, 2026)].sort_values(["year", "round"])
    if data.empty:
        return [], {}, []

    if data.duplicated(["raceId", "mode"]).any():
        raise ValueError("Duplicate race/model entries in the saved evaluation")
    if not np.isfinite(data[["model_mae", "baseline_mae"]].to_numpy()).all():
        raise ValueError("Saved MAE values must be finite")
    if data[["model_mae", "baseline_mae"]].lt(0).any().any():
        raise ValueError("Saved MAE values cannot be negative")
    if not set(data["mode"]).issubset({"pre", "post"}):
        raise ValueError("Unknown model in the saved evaluation")
    if not data.groupby("raceId")["mode"].nunique().eq(2).all():
        raise ValueError("Pre and post must be evaluated on the same races")

    results = []
    sensitivity = []
    for mode in ["pre", "post"]:
        races = data.loc[data["mode"].eq(mode)]
        baseline = races["baseline_name"].unique()
        if len(baseline) != 1:
            raise ValueError("Each model must have one consistent baseline")

        model_mae = float(races["model_mae"].mean())
        baseline_mae = float(races["baseline_mae"].mean())
        intervals = {}
        for length in range(1, 7):
            samples = bootstrap_gain(races, length)
            intervals[length] = np.quantile(samples, [0.025, 0.975, 0.0125, 0.9875])
            sensitivity.append({
                "mode": mode,
                "block_length": length,
                "ci_low": float(intervals[length][0]),
                "ci_high": float(intervals[length][1]),
            })

        low, high, adjusted_low, adjusted_high = intervals[BLOCK_LENGTH]
        results.append({
            "mode": mode,
            "baseline": baseline[0],
            "model_mae": model_mae,
            "baseline_mae": baseline_mae,
            "gain": baseline_mae - model_mae,
            "ci_low": float(low),
            "ci_high": float(high),
            "adjusted_low": float(adjusted_low),
            "adjusted_high": float(adjusted_high),
        })

    counts = data.drop_duplicates("raceId").groupby("year").size().to_dict()
    return results, counts, sensitivity
