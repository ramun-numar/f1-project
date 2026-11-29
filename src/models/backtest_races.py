# Made by AI
from pathlib import Path
import argparse
import json
import sys

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from models import features
from models.model import create_model


OUTPUT_DIR = PROJECT_DIR / "data" / "evaluation"
ALPHA_PATH = OUTPUT_DIR / "ridge_alpha_best.json"


def main(start_year=2020, end_year=2026):
    if start_year > end_year:
        raise ValueError("The start year must not exceed the end year")

    with ALPHA_PATH.open() as file:
        alphas = json.load(file)

    data = features.prepare_features(
        history_cutoff=pd.Timestamp(year=end_year, month=12, day=31)
    )
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["date", "raceId", "driverId"])

    # include 2019 to calibrate uncertainty for forecasts starting in 2020
    evaluation = data.loc[data["year"].between(min(start_year, 2019), end_year)]
    total = evaluation["raceId"].nunique()
    if not data["year"].between(start_year, end_year).any():
        raise ValueError("No recorded races found for the selected years")

    feature_sets = {
        "pre": features.pre_race_numeric_features,
        "post": features.post_qualifying_numeric_features,
    }
    metrics = []
    predictions = []

    for number, (race_id, race) in enumerate(
        evaluation.groupby("raceId", sort=False), start=1
    ):
        race = race.sort_values("driverId").copy()
        race_date = race["date"].iloc[0]

        # train only on earlier races within the previous ten years
        train = data.loc[
            data["date"].ge(race_date - pd.DateOffset(years=10))
            & data["date"].lt(race_date)
            & data["finish_fraction"].notna()
        ]
        scored = race["finish_fraction"].notna()
        if train.empty or not scored.any():
            raise ValueError(f"Race {race_id} has no training data or valid targets")

        for mode, numeric_columns in feature_sets.items():
            columns = numeric_columns + features.categorical_features
            alpha = float(alphas[mode])
            model = create_model(
                numeric_columns, features.categorical_features, alpha=alpha
            )
            model.fit(train[columns], train["finish_fraction"])

            # rank all participants before excluding non-starters from scoring
            scores = pd.Series(model.predict(race[columns]), index=race.index)
            positions = scores.rank(method="first")

            # use a baseline available at the same prediction time
            if mode == "pre":
                baseline_scores = (
                    race["driver_finish_5"]
                    .fillna(race["team_finish_5"])
                    .fillna(train["finish_fraction"].median())
                )
                baseline_name = "Recent-form baseline"
            else:
                baseline_scores = race["qualificationPositionNumber"].fillna(
                    float("inf")
                )
                baseline_name = "Qualifying baseline"

            baseline_positions = baseline_scores.rank(method="first")
            actual = race.loc[scored, "positionDisplayOrder"]

            metrics.append({
                "year": int(race["year"].iloc[0]),
                "round": int(race["round"].iloc[0]),
                "raceId": int(race_id),
                "mode": mode,
                "alpha": alpha,
                "drivers_scored": int(scored.sum()),
                "model_mae": float((positions.loc[scored] - actual).abs().mean()),
                "baseline_name": baseline_name,
                "baseline_mae": float(
                    (baseline_positions.loc[scored] - actual).abs().mean()
                ),
            })

            detail = race[[
                "year", "round", "raceId", "driverId", "constructorId"
            ]].copy()
            detail["mode"] = mode
            detail["alpha"] = alpha
            detail["date"] = race_date.strftime("%Y-%m-%d")
            detail["finish_fraction"] = race["finish_fraction"]
            detail["predicted_score"] = scores
            detail["predicted_position"] = positions.astype(int)
            detail["baseline_position"] = baseline_positions.astype(int)
            detail["actual_position"] = race["positionDisplayOrder"].where(scored)
            detail["scored"] = scored
            predictions.append(detail)

        print(
            f"[{number}/{total}] {int(race['year'].iloc[0])} "
            f"round {int(race['round'].iloc[0])} complete",
            flush=True,
        )

    # save the evaluation separately from published race forecasts
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(metrics)
    summary = summary.loc[summary["year"].between(start_year, end_year)].sort_values(
        ["year", "round", "mode"]
    )
    all_predictions = pd.concat(predictions, ignore_index=True)
    details = all_predictions.loc[
        all_predictions["year"].between(start_year, end_year)
    ].sort_values(
        ["year", "round", "mode", "predicted_position"]
    )
    summary.to_csv(OUTPUT_DIR / "race_mae.csv", index=False)
    details.to_csv(OUTPUT_DIR / "race_backtest_predictions.csv", index=False)

    # calibrate simulation noise from pre-qualifying errors in 2019-2024
    calibration = all_predictions.loc[
        all_predictions["mode"].eq("pre")
        & all_predictions["year"].between(2019, 2024)
        & all_predictions["scored"]
    ].copy()
    calibration["score_error"] = (
        calibration["finish_fraction"] - calibration["predicted_score"]
    )
    calibration["ranking_error"] = (
        calibration["score_error"]
        - calibration.groupby("raceId")["score_error"].transform("mean")
    )
    calibration.rename(columns={"predicted_score": "ridge_score"})[[
        "raceId", "year", "date", "driverId", "constructorId", "alpha",
        "finish_fraction", "ridge_score", "score_error", "ranking_error",
    ]].to_csv(OUTPUT_DIR / "pre_race_errors.csv", index=False)

    metadata = {
        "start_year": start_year,
        "end_year": end_year,
        "races_evaluated": int(summary["raceId"].nunique()),
        "alphas": alphas,
        "training_window_years": 10,
        "participant_assumption": "historical participant list assumed known",
        "scoring": "non-starters excluded after ranking all participants",
        "aggregation": "mean driver error within each race; equal race weights",
        "historical_reconstruction": True,
        "alpha_selection_years": "2019-2024",
        "evaluation_note": "2020-2024 overlaps the alpha selection period",
        "uncertainty_calibration_years": "2019-2024",
    }
    with (OUTPUT_DIR / "race_backtest_metadata.json").open("w") as file:
        json.dump(metadata, file, indent=2)

    print("\nAverage race MAE:")
    print(summary.groupby("mode")[["model_mae", "baseline_mae"]].mean().round(3))
    print(f"\nHistorical race evaluation saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-year", type=int, default=2020)
    parser.add_argument("--end-year", type=int, default=2026)
    settings = parser.parse_args()
    main(settings.start_year, settings.end_year)
