
"""Evaluate persistent anomaly alerts on development engines."""

from pathlib import Path

import pandas as pd

from src.evaluation.cross_validation import (
    load_development_data,
    get_fold_data,
)
from src.models.rul_target_experiment import load_cv_plan
from .isolation_forest import AnomalyModel


def main():
    data = load_development_data("FD001")
    plan = load_cv_plan("FD001")

    records = []
    trajectories = []

    for fold in plan["folds"]:
        train, val = get_fold_data(data, fold)

        model = AnomalyModel(
            mode="A3",
            reference_cycles=20,
            n_estimators=200,
            seed=42,
        ).fit(train)

        scores = model.predict(
            val, percentile=99
        ).sort_values(["engine_id", "cycle"])

        scores["RUL"] = (
            scores.groupby("engine_id")["cycle"]
            .transform("max") - scores["cycle"]
        )

        scores["Fold"] = fold["fold_id"]

        for persistence in (1, 3, 5, 10):

            alerts = scores.groupby(
                "engine_id"
            )["Is_Anomalous"].transform(
                lambda s: s.astype(int).rolling(
                    persistence,
                    min_periods=persistence
                ).sum().eq(persistence)
            )

            scores[f"Alert_P{persistence}"] = alerts

            for engine_id, group in scores.groupby(
                "engine_id"
            ):
                alert = group[f"Alert_P{persistence}"]

                early = group["cycle"] <= 20
                late = group["RUL"] <= 25

                triggered = group.loc[alert]

                first = (
                    triggered.iloc[0]
                    if not triggered.empty
                    else None
                )

                records.append({
                    "Fold": fold["fold_id"],
                    "engine_id": engine_id,
                    "Persistence": persistence,
                    "Early_Alert_Rate": float(
                        alert[early].mean()
                    ),
                    "Late_Alert_Rate": float(
                        alert[late].mean()
                    ),
                    "Early_Engine_Alert": bool(
                        alert[early].any()
                    ),
                    "Late_Engine_Detected": bool(
                        alert[late].any()
                    ),
                    "Ever_Detected": first is not None,
                    "First_Alert_Cycle": (
                        int(first["cycle"])
                        if first is not None else None
                    ),
                    "First_Alert_RUL": (
                        int(first["RUL"])
                        if first is not None else None
                    ),
                })

        trajectories.append(scores)
        print(f"Fold {fold['fold_id']} completed")

    results = pd.DataFrame(records)

    assert len(results) == 320
    assert results["engine_id"].nunique() == 80
    assert not results.duplicated(
        ["engine_id", "Persistence"]
    ).any()

    summary = results.groupby(
        "Persistence"
    ).agg(
        Engines=("engine_id", "nunique"),
        Early_Alert_Rate=("Early_Alert_Rate", "mean"),
        Late_Alert_Rate=("Late_Alert_Rate", "mean"),
        Early_Engine_Alert_Rate=(
            "Early_Engine_Alert", "mean"
        ),
        Late_Engine_Detection_Rate=(
            "Late_Engine_Detected", "mean"
        ),
        Ever_Detection_Rate=("Ever_Detected", "mean"),
        Median_First_Alert_RUL=(
            "First_Alert_RUL", "median"
        ),
        Mean_First_Alert_RUL=(
            "First_Alert_RUL", "mean"
        ),
    ).reset_index()

    output = Path(
        "reports/FD001/anomaly_persistence"
    )
    output.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output / "engine_metrics.csv", index=False
    )

    summary.to_csv(
        output / "comparison.csv", index=False
    )

    pd.concat(
        trajectories, ignore_index=True
    ).to_csv(
        output / "score_trajectories.csv", index=False
    )

    print("\n--- Persistence Comparison ---")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
