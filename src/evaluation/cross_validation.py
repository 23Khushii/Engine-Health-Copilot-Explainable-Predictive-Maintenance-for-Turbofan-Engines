
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold

from src.preprocessing.data_loader import load_dataset


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42

N_SPLITS = 5

MIN_OBSERVED_CYCLES = 30

OBSERVATION_FRACTIONS = (
    0.15,
    0.30,
    0.50,
    0.70,
    0.90
)


# --------------------------------------------------
# Load development data
# --------------------------------------------------

def load_development_data(subset="FD001"):
    """
    Recover raw histories for the original training
    engines only.

    Existing validation engines and official test
    engines are excluded from cross-validation.
    """

    raw_df = load_dataset(
        subset=subset,
        split="train"
    )

    processed_train = pd.read_csv(
        PROCESSED_DIR
        / subset
        / "train.csv",
        usecols=["engine_id", "cycle"]
    )

    processed_validation = pd.read_csv(
        PROCESSED_DIR
        / subset
        / "validation.csv",
        usecols=["engine_id", "cycle"]
    )

    development_engines = set(
        processed_train["engine_id"]
    )

    validation_engines = set(
        processed_validation["engine_id"]
    )

    if development_engines.intersection(
        validation_engines
    ):

        raise ValueError(
            "Development-validation engine leakage"
        )

    raw_engines = set(raw_df["engine_id"])

    if (
        development_engines | validation_engines
    ) != raw_engines:

        raise ValueError(
            "Processed engine IDs do not match "
            "the original training dataset"
        )

    development_df = raw_df[
        raw_df["engine_id"].isin(
            development_engines
        )
    ].copy()

    development_df = (
        development_df
        .sort_values(["engine_id", "cycle"])
        .reset_index(drop=True)
    )

    # Verify complete raw development histories.
    raw_keys = (
        development_df[["engine_id", "cycle"]]
        .reset_index(drop=True)
    )

    processed_keys = (
        processed_train
        .sort_values(["engine_id", "cycle"])
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        raw_keys,
        processed_keys,
        check_dtype=False
    )

    print("\n--- Development Dataset ---")

    print(
        "Development engines:",
        len(development_engines)
    )

    print(
        "Excluded validation engines:",
        len(validation_engines)
    )

    print(
        "Development observations:",
        len(development_df)
    )

    return development_df


# --------------------------------------------------
# Engine-grouped fold generation
# --------------------------------------------------

def create_engine_folds(
    df,
    n_splits=N_SPLITS,
    random_state=RANDOM_STATE
):
    """
    Split unique engine IDs instead of individual
    observations.
    """

    required_columns = {
        "engine_id",
        "cycle"
    }

    if not required_columns.issubset(df.columns):

        raise ValueError(
            "Required engine columns are missing"
        )

    if df.empty:

        raise ValueError(
            "Development dataset is empty"
        )

    if df[["engine_id", "cycle"]].isna().any().any():

        raise ValueError(
            "Missing engine IDs or cycles"
        )

    if df.duplicated(
        ["engine_id", "cycle"]
    ).any():

        raise ValueError(
            "Duplicate engine-cycle observations"
        )

    engine_ids = np.sort(
        df["engine_id"].unique()
    )

    if not 2 <= n_splits <= len(engine_ids):

        raise ValueError(
            "Invalid number of cross-validation folds"
        )

    splitter = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    folds = []

    for fold_id, (
        train_indices,
        eval_indices
    ) in enumerate(
        splitter.split(engine_ids),
        start=1
    ):

        train_engines = engine_ids[
            train_indices
        ]

        eval_engines = engine_ids[
            eval_indices
        ]

        folds.append({
            "fold_id": fold_id,

            "train_engines": [
                int(engine)
                for engine in train_engines
            ],

            "eval_engines": [
                int(engine)
                for engine in eval_engines
            ]
        })

    validate_engine_folds(
        folds,
        engine_ids
    )

    return folds


# --------------------------------------------------
# Fold integrity checks
# --------------------------------------------------

def validate_engine_folds(folds, engine_ids):
    """
    Ensure every engine appears in exactly one
    evaluation fold.
    """

    all_engines = set(engine_ids)

    all_evaluation_engines = []

    for fold in folds:

        train_ids = set(
            fold["train_engines"]
        )

        eval_ids = set(
            fold["eval_engines"]
        )

        if not train_ids or not eval_ids:

            raise ValueError(
                "Empty training or evaluation fold"
            )

        if train_ids.intersection(eval_ids):

            raise ValueError(
                f"Engine leakage in fold "
                f"{fold['fold_id']}"
            )

        if train_ids.union(eval_ids) != all_engines:

            raise ValueError(
                f"Incomplete engine coverage in "
                f"fold {fold['fold_id']}"
            )

        all_evaluation_engines.extend(
            fold["eval_engines"]
        )

    if len(all_evaluation_engines) != len(
        set(all_evaluation_engines)
    ):

        raise ValueError(
            "Repeated evaluation engines across folds"
        )

    if set(all_evaluation_engines) != all_engines:

        raise ValueError(
            "Some engines are missing from evaluation"
        )

    return True


# --------------------------------------------------
# Extract raw fold datasets
# --------------------------------------------------

def get_fold_data(df, fold):
    """
    Return raw training and evaluation histories.

    Preprocessing must be fitted independently
    using the training histories of each fold.
    """

    train_df = df[
        df["engine_id"].isin(
            fold["train_engines"]
        )
    ].copy()

    eval_df = df[
        df["engine_id"].isin(
            fold["eval_engines"]
        )
    ].copy()

    train_df = (
        train_df
        .sort_values(["engine_id", "cycle"])
        .reset_index(drop=True)
    )

    eval_df = (
        eval_df
        .sort_values(["engine_id", "cycle"])
        .reset_index(drop=True)
    )

    if train_df.empty or eval_df.empty:

        raise ValueError(
            "Empty fold dataset"
        )

    if set(train_df["engine_id"]) != set(
        fold["train_engines"]
    ):

        raise ValueError(
            "Missing training engines"
        )

    if set(eval_df["engine_id"]) != set(
        fold["eval_engines"]
    ):

        raise ValueError(
            "Missing evaluation engines"
        )

    return train_df, eval_df


# --------------------------------------------------
# Multi-stage evaluation observations
# --------------------------------------------------

def create_evaluation_points(
    df,
    fractions=OBSERVATION_FRACTIONS,
    min_observed_cycles=MIN_OBSERVED_CYCLES
):
    """
    Select multiple historical observation points
    for each engine.

    Complete engine lifetime is used only to
    construct evaluation points and ground truth.

    It must never be supplied as a model feature.
    """

    if df.empty:

        raise ValueError(
            "Evaluation dataset is empty"
        )

    if min_observed_cycles < 1:

        raise ValueError(
            "Minimum observed cycles must be positive"
        )

    fractions = tuple(fractions)

    if not fractions:

        raise ValueError(
            "Observation fractions cannot be empty"
        )

    if any(
        not np.isfinite(fraction)
        or not 0 < fraction < 1
        for fraction in fractions
    ):

        raise ValueError(
            "Observation fractions must be "
            "strictly between zero and one"
        )

    if len(set(fractions)) != len(fractions):

        raise ValueError(
            "Duplicate observation fractions"
        )

    records = []

    for engine_id, engine_df in df.groupby(
        "engine_id",
        sort=True
    ):

        engine_df = engine_df.sort_values(
            "cycle"
        )

        cycles = engine_df["cycle"].to_numpy()

        expected_cycles = np.arange(
            1,
            len(cycles) + 1
        )

        if not np.array_equal(
            cycles,
            expected_cycles
        ):

            raise ValueError(
                f"Engine {engine_id} does not "
                "contain a complete cycle history"
            )

        lifetime = int(cycles[-1])

        if lifetime <= min_observed_cycles:

            raise ValueError(
                f"Engine {engine_id} has "
                "insufficient observations"
            )

        selected_cycles = set()

        for fraction in sorted(fractions):

            observed_cycle = int(
                np.floor(lifetime * fraction)
            )

            observed_cycle = max(
                observed_cycle,
                min_observed_cycles
            )

            observed_cycle = min(
                observed_cycle,
                lifetime - 1
            )

            if observed_cycle in selected_cycles:

                continue

            selected_cycles.add(
                observed_cycle
            )

            records.append({
                "engine_id": int(engine_id),

                "cycle": observed_cycle,

                "RUL": (
                    lifetime - observed_cycle
                ),

                "observation_fraction": fraction,

                "observed_lifetime_fraction": (
                    observed_cycle / lifetime
                )
            })

    points = pd.DataFrame(records)

    points = (
        points
        .sort_values(["engine_id", "cycle"])
        .reset_index(drop=True)
    )

    if points.duplicated(
        ["engine_id", "cycle"]
    ).any():

        raise ValueError(
            "Duplicate evaluation points"
        )

    if (points["RUL"] <= 0).any():

        raise ValueError(
            "Invalid evaluation RUL"
        )

    return points


# --------------------------------------------------
# RUL range classification
# --------------------------------------------------

def assign_rul_range(rul):
    """
    Classify evaluation observations by actual RUL.

    These are analysis categories, not validated
    aviation maintenance thresholds.
    """

    if rul <= 25:

        return "0-25"

    if rul <= 50:

        return "26-50"

    if rul <= 75:

        return "51-75"

    if rul <= 100:

        return "76-100"

    if rul <= 125:

        return "101-125"

    if rul <= 150:

        return "126-150"

    return "151+"


# --------------------------------------------------
# Generate and save cross-validation plan
# --------------------------------------------------

def run_cross_validation_setup(subset="FD001"):

    development_df = load_development_data(
        subset
    )

    folds = create_engine_folds(
        development_df
    )

    output_dir = (
        REPORTS_DIR
        / subset
        / "cross_validation"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summaries = []

    all_points = []

    print("\n--- Cross-Validation Folds ---")

    for fold in folds:

        fold_id = fold["fold_id"]

        train_df, eval_df = get_fold_data(
            development_df,
            fold
        )

        evaluation_points = (
            create_evaluation_points(eval_df)
        )

        evaluation_points.insert(
            0,
            "fold_id",
            fold_id
        )

        evaluation_points["RUL_Range"] = (
            evaluation_points["RUL"]
            .apply(assign_rul_range)
        )

        evaluation_points.to_csv(
            output_dir
            / f"fold_{fold_id}_evaluation_points.csv",
            index=False
        )

        summary = {
            "Fold": fold_id,

            "Training_Engines": (
                train_df["engine_id"].nunique()
            ),

            "Evaluation_Engines": (
                eval_df["engine_id"].nunique()
            ),

            "Training_Rows": len(train_df),

            "Evaluation_History_Rows": len(
                eval_df
            ),

            "Evaluation_Points": len(
                evaluation_points
            ),

            "Mean_Evaluation_RUL": float(
                evaluation_points["RUL"].mean()
            )
        }

        summaries.append(summary)

        all_points.append(
            evaluation_points
        )

    summary_df = pd.DataFrame(
        summaries
    )

    points_df = pd.concat(
        all_points,
        ignore_index=True
    )

    if points_df.duplicated(
        ["engine_id", "cycle"]
    ).any():

        raise ValueError(
            "Duplicate observations across folds"
        )

    if set(points_df["engine_id"]) != set(
        development_df["engine_id"]
    ):

        raise ValueError(
            "Incomplete evaluation engine coverage"
        )

    engine_fold_counts = (
        points_df.groupby("engine_id")["fold_id"]
        .nunique()
    )

    if not engine_fold_counts.eq(1).all():

        raise ValueError(
            "Engine appears in multiple "
            "evaluation folds"
        )

    summary_df.to_csv(
        output_dir / "fold_summary.csv",
        index=False
    )

    points_df.to_csv(
        output_dir / "all_evaluation_points.csv",
        index=False
    )

    rul_distribution = (
        points_df["RUL_Range"]
        .value_counts()
        .reindex(
            [
                "0-25",
                "26-50",
                "51-75",
                "76-100",
                "101-125",
                "126-150",
                "151+"
            ],
            fill_value=0
        )
        .rename_axis("RUL_Range")
        .reset_index(name="Observations")
    )

    rul_distribution.to_csv(
        output_dir / "rul_distribution.csv",
        index=False
    )

    configuration = {
        "subset": subset,

        "random_state": RANDOM_STATE,

        "n_splits": N_SPLITS,

        "min_observed_cycles": (
            MIN_OBSERVED_CYCLES
        ),

        "observation_fractions": list(
            OBSERVATION_FRACTIONS
        ),

        "development_engines": sorted(
            int(engine)
            for engine in development_df[
                "engine_id"
            ].unique()
        ),

        "folds": folds
    }

    with open(
        output_dir / "cv_configuration.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            configuration,
            file,
            indent=4
        )

    print(
        summary_df.round(4)
        .to_string(index=False)
    )

    print("\n--- Evaluation Coverage ---")

    print(
        "Unique evaluation engines:",
        points_df["engine_id"].nunique()
    )

    print(
        "Total evaluation observations:",
        len(points_df)
    )

    print(
        "Minimum actual RUL:",
        points_df["RUL"].min()
    )

    print(
        "Maximum actual RUL:",
        points_df["RUL"].max()
    )

    print(
        "Mean actual RUL:",
        round(points_df["RUL"].mean(), 4)
    )

    print("\n--- RUL Distribution ---")

    print(
        rul_distribution.to_string(
            index=False
        )
    )

    print(
        "\nEngine-grouped fold integrity "
        "checks passed."
    )

    print("\nReports saved to:")

    print(output_dir)

    print(
        "\nCross-validation setup "
        "completed successfully!"
    )

    return folds, points_df


if __name__ == "__main__":

    run_cross_validation_setup("FD001")
