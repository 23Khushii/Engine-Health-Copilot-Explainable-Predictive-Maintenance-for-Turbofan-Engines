
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from src.preprocessing.pipeline import (
    PreprocessingPipeline
)

from src.evaluation.cross_validation import (
    load_development_data,
    get_fold_data,
    validate_engine_folds,
    create_evaluation_points,
    assign_rul_range
)

from src.evaluation.metrics import (
    evaluate_model,
    generate_error_report
)

from src.models.xgboost_model import DEFAULT_PARAMS


PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42

RUL_CAPS = (
    100,
    125,
    150,
    175,
    200,
    None
)


# --------------------------------------------------
# Target configuration
# --------------------------------------------------

def get_experiment_name(rul_cap):

    if rul_cap is None:
        return "Uncapped"

    return f"Cap_{rul_cap}"


def prepare_target(rul_values, rul_cap):

    values = np.asarray(
        rul_values,
        dtype=float
    )

    if values.ndim != 1 or values.size == 0:
        raise ValueError(
            "RUL must be a nonempty 1D array"
        )

    if not np.isfinite(values).all():
        raise ValueError("Invalid RUL values")

    if (values < 0).any():
        raise ValueError("Negative RUL values")

    if rul_cap is None:
        return values.copy()

    if not np.isfinite(rul_cap) or rul_cap <= 0:
        raise ValueError("Invalid RUL cap")

    return np.minimum(values, rul_cap)


def clip_predictions(predictions, rul_cap):

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    if not np.isfinite(predictions).all():
        raise ValueError("Invalid predictions")

    if rul_cap is None:
        return np.maximum(predictions, 0)

    if not np.isfinite(rul_cap) or rul_cap <= 0:
        raise ValueError("Invalid RUL cap")

    return np.clip(
        predictions,
        0,
        rul_cap
    )


# --------------------------------------------------
# Load saved cross-validation plan
# --------------------------------------------------

def load_cv_plan(subset="FD001"):

    path = (
        REPORTS_DIR
        / subset
        / "cross_validation"
        / "cv_configuration.json"
    )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    if config["subset"] != subset:
        raise ValueError(
            "Cross-validation subset mismatch"
        )

    return config


# --------------------------------------------------
# Inner engine split
# --------------------------------------------------

def create_inner_split(
    train_df,
    random_state=RANDOM_STATE
):

    engine_ids = np.sort(
        train_df["engine_id"].unique()
    )

    fit_ids, stopping_ids = train_test_split(
        engine_ids,
        test_size=0.20,
        random_state=random_state
    )

    fit_df = train_df[
        train_df["engine_id"].isin(fit_ids)
    ].copy()

    stopping_df = train_df[
        train_df["engine_id"].isin(stopping_ids)
    ].copy()

    if not set(fit_ids).isdisjoint(stopping_ids):
        raise ValueError("Inner engine leakage")

    if len(fit_df) + len(stopping_df) != len(train_df):
        raise ValueError("Incomplete inner split")

    return fit_df, stopping_df


# --------------------------------------------------
# Select evaluation observations
# --------------------------------------------------

def select_evaluation_rows(
    processed_df,
    evaluation_points
):

    selected = evaluation_points.merge(
        processed_df,
        on=["engine_id", "cycle"],
        how="left",
        validate="one_to_one",
        suffixes=("_expected", ""),
        indicator=True
    )

    if not selected["_merge"].eq("both").all():
        raise ValueError(
            "Missing evaluation observations"
        )

    np.testing.assert_array_equal(
        selected["RUL_expected"],
        selected["RUL"]
    )

    return selected.drop(
        columns=["RUL_expected", "_merge"]
    )


# --------------------------------------------------
# Prepare reusable fold data
# --------------------------------------------------

def prepare_fold(
    development_df,
    fold,
    config
):

    fold_id = fold["fold_id"]

    outer_train, outer_eval = get_fold_data(
        development_df,
        fold
    )

    inner_fit, inner_stop = create_inner_split(
        outer_train,
        random_state=RANDOM_STATE + fold_id
    )

    # Inner preprocessing is fitted only on
    # the inner fitting engines.
    inner_pipeline = PreprocessingPipeline()

    inner_train_processed = (
        inner_pipeline.fit_transform(inner_fit)
    )

    inner_stop_processed = (
        inner_pipeline.transform(
            inner_stop,
            include_rul=True
        )
    )

    inner_features = (
        inner_pipeline.get_model_features()
    )

    # Outer preprocessing is independently fitted
    # on all outer training engines.
    outer_pipeline = PreprocessingPipeline()

    outer_train_processed = (
        outer_pipeline.fit_transform(outer_train)
    )

    outer_eval_processed = (
        outer_pipeline.transform(
            outer_eval,
            include_rul=True
        )
    )

    outer_features = (
        outer_pipeline.get_model_features()
    )

    evaluation_points = create_evaluation_points(
        outer_eval,
        fractions=config["observation_fractions"],
        min_observed_cycles=(
            config["min_observed_cycles"]
        )
    )

    evaluation_rows = select_evaluation_rows(
        outer_eval_processed,
        evaluation_points
    )

    # Prevent target and metadata leakage.
    forbidden = {
        "engine_id",
        "RUL",
        "RUL_capped",
        "observation_fraction",
        "observed_lifetime_fraction"
    }

    for features in [
        inner_features,
        outer_features
    ]:

        if forbidden.intersection(features):
            raise ValueError(
                "Target or metadata leakage"
            )

    return {
        "fold_id": fold_id,

        "inner_train": inner_train_processed,

        "inner_stop": inner_stop_processed,

        "inner_features": inner_features,

        "outer_train": outer_train_processed,

        "outer_eval": evaluation_rows,

        "outer_features": outer_features
    }


# --------------------------------------------------
# Train one experiment on one fold
# --------------------------------------------------

def train_experiment_fold(
    fold_data,
    rul_cap,
    params=None
):

    start_time = time.perf_counter()

    inner_train = fold_data["inner_train"]

    inner_stop = fold_data["inner_stop"]

    inner_features = fold_data["inner_features"]

    outer_train = fold_data["outer_train"]

    outer_eval = fold_data["outer_eval"]

    outer_features = fold_data["outer_features"]

    model_params = DEFAULT_PARAMS.copy()

    if params is not None:
        model_params.update(params)

    model_params["verbosity"] = 0

    # Stage 1: select number of trees.
    stopping_model = XGBRegressor(
        **model_params
    )

    stopping_model.fit(
        inner_train[inner_features],

        prepare_target(
            inner_train["RUL"],
            rul_cap
        ),

        eval_set=[(
            inner_stop[inner_features],

            prepare_target(
                inner_stop["RUL"],
                rul_cap
            )
        )],

        verbose=False
    )

    best_tree_count = (
        stopping_model.best_iteration + 1
    )

    # Stage 2: refit on all outer training engines.
    final_params = model_params.copy()

    final_params.pop(
        "early_stopping_rounds",
        None
    )

    final_params["n_estimators"] = best_tree_count

    model = XGBRegressor(
        **final_params
    )

    model.fit(
        outer_train[outer_features],

        prepare_target(
            outer_train["RUL"],
            rul_cap
        ),

        verbose=False
    )

    raw_predictions = model.predict(
        outer_eval[outer_features]
    )

    predictions = clip_predictions(
        raw_predictions,
        rul_cap
    )

    # Evaluate every configuration against
    # original, uncapped RUL.
    y_true = outer_eval["RUL"].to_numpy()

    results = evaluate_model(
        y_true,
        predictions
    )

    elapsed = time.perf_counter() - start_time

    results.update({
        "Experiment": get_experiment_name(rul_cap),

        "Fold": fold_data["fold_id"],

        "RUL_Cap": (
            rul_cap
            if rul_cap is not None
            else "None"
        ),

        "Number_of_Trees": best_tree_count,

        "Number_of_Features": len(
            outer_features
        ),

        "Training_Time_Seconds": elapsed,

        "Inner_Stopping_RMSE": float(
            stopping_model.best_score
        )
    })

    report = generate_error_report(
        y_true,
        predictions
    )

    report.insert(
        0,
        "engine_id",
        outer_eval["engine_id"].to_numpy()
    )

    report.insert(
        1,
        "cycle",
        outer_eval["cycle"].to_numpy()
    )

    report.insert(
        0,
        "Fold",
        fold_data["fold_id"]
    )

    report.insert(
        0,
        "Experiment",
        get_experiment_name(rul_cap)
    )

    report["Raw_Predicted_RUL"] = raw_predictions

    report["RUL_Range"] = (
        report["Actual_RUL"].apply(
            assign_rul_range
        )
    )

    return results, report


# --------------------------------------------------
# Aggregate out-of-fold predictions
# --------------------------------------------------

def summarize_experiments(
    predictions_df,
    fold_metrics_df
):

    summaries = []

    for experiment, group in predictions_df.groupby(
        "Experiment",
        sort=False
    ):

        if group.duplicated(
            ["engine_id", "cycle"]
        ).any():

            raise ValueError(
                "Duplicate out-of-fold predictions"
            )

        results = evaluate_model(
            group["Actual_RUL"],
            group["Predicted_RUL"]
        )

        fold_results = fold_metrics_df[
            fold_metrics_df["Experiment"]
            == experiment
        ]

        engine_mse = (
            group.groupby("engine_id")[
                "Squared_Error"
            ].mean()
        )

        results.update({
            "Experiment": experiment,

            "Unique_Engines": (
                group["engine_id"].nunique()
            ),

            "Engine_Balanced_RMSE": float(
                np.sqrt(engine_mse.mean())
            ),

            "Fold_RMSE_Mean": float(
                fold_results["RMSE"].mean()
            ),

            "Fold_RMSE_Std": float(
                fold_results["RMSE"].std(ddof=1)
            ),

            "Mean_Number_of_Trees": float(
                fold_results[
                    "Number_of_Trees"
                ].mean()
            ),

            "Total_Training_Time_Seconds": float(
                fold_results[
                    "Training_Time_Seconds"
                ].sum()
            )
        })

        summaries.append(results)

    return (
        pd.DataFrame(summaries)
        .sort_values("RMSE")
        .reset_index(drop=True)
    )


# --------------------------------------------------
# Performance by degradation stage
# --------------------------------------------------

def summarize_rul_ranges(predictions_df):

    summaries = []

    grouped = predictions_df.groupby(
        ["Experiment", "RUL_Range"]
    )

    for (experiment, rul_range), group in grouped:

        results = evaluate_model(
            group["Actual_RUL"],
            group["Predicted_RUL"]
        )

        results.update({
            "Experiment": experiment,
            "RUL_Range": rul_range,
            "Unique_Engines": (
                group["engine_id"].nunique()
            )
        })

        summaries.append(results)

    return pd.DataFrame(summaries)


# --------------------------------------------------
# Visualizations
# --------------------------------------------------

def save_comparison_plots(
    summary_df,
    range_df,
    predictions_df,
    figure_dir
):

    # 1. Overall RMSE comparison.
    ordered = summary_df.sort_values(
        "RMSE",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        ordered["Experiment"],
        ordered["RMSE"]
    )

    ax.set_xlabel("Out-of-fold RMSE (cycles)")
    ax.set_title("RUL Training-Target Comparison")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        figure_dir / "rmse_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # 2. Mean NASA penalty comparison.
    ordered = summary_df.sort_values(
        "Mean_NASA_Score",
        ascending=False
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        ordered["Experiment"],
        ordered["Mean_NASA_Score"]
    )

    ax.set_xlabel("Mean NASA penalty")
    ax.set_title("Asymmetric Prediction Penalty")
    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        figure_dir / "nasa_score_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # 3. Error across RUL ranges.
    ranges = [
        "0-25",
        "26-50",
        "51-75",
        "76-100",
        "101-125",
        "126-150",
        "151+"
    ]

    pivot = range_df.pivot(
        index="RUL_Range",
        columns="Experiment",
        values="RMSE"
    ).reindex(ranges)

    ax = pivot.plot(
        kind="bar",
        figsize=(13, 7)
    )

    ax.set_xlabel("Actual RUL range")
    ax.set_ylabel("RMSE (cycles)")
    ax.set_title("Prediction Error by RUL Range")

    ax.grid(axis="y", alpha=0.3)

    ax.legend(
        title="Training target"
    )

    fig = ax.get_figure()

    fig.tight_layout()

    fig.savefig(
        figure_dir / "rul_range_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # 4. Best candidate versus Cap_125.
    best_name = summary_df.iloc[0]["Experiment"]

    fig, ax = plt.subplots(figsize=(9, 7))

    for experiment in dict.fromkeys([
        "Cap_125",
        best_name
    ]):

        group = predictions_df[
            predictions_df["Experiment"]
            == experiment
        ]

        ax.scatter(
            group["Actual_RUL"],
            group["Predicted_RUL"],
            alpha=0.45,
            s=18,
            label=experiment
        )

    maximum = max(
        predictions_df["Actual_RUL"].max(),
        predictions_df["Predicted_RUL"].max()
    )

    ax.plot(
        [0, maximum],
        [0, maximum],
        linestyle="--",
        label="Perfect prediction"
    )

    ax.set_xlabel("Actual RUL")
    ax.set_ylabel("Predicted RUL")
    ax.set_title("Best Candidate vs Cap_125")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        figure_dir / "prediction_comparison.png",
        dpi=200
    )

    plt.close(fig)


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def run_rul_target_experiment(subset="FD001"):

    start_time = time.perf_counter()

    development_df = load_development_data(
        subset
    )

    config = load_cv_plan(subset)

    folds = config["folds"]

    validate_engine_folds(
        folds,
        development_df["engine_id"].unique()
    )

    output_dir = (
        REPORTS_DIR
        / subset
        / "rul_target_experiment"
    )

    figure_dir = output_dir / "figures"

    figure_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n--- Preparing Cross-Validation Folds ---")

    prepared_folds = []

    for fold in folds:

        prepared = prepare_fold(
            development_df,
            fold,
            config
        )

        prepared_folds.append(prepared)

        print(
            f"Fold {fold['fold_id']} prepared | "
            f"Inner fit engines: "
            f"{prepared['inner_train']['engine_id'].nunique()} | "
            f"Stopping engines: "
            f"{prepared['inner_stop']['engine_id'].nunique()} | "
            f"Evaluation points: "
            f"{len(prepared['outer_eval'])}"
        )

    all_metrics = []

    all_predictions = []

    print("\n--- RUL Target Experiments ---")

    total_runs = len(RUL_CAPS) * len(folds)

    run_number = 0

    for rul_cap in RUL_CAPS:

        experiment = get_experiment_name(rul_cap)

        print(f"\nExperiment: {experiment}")

        for fold_data in prepared_folds:

            run_number += 1

            results, report = train_experiment_fold(
                fold_data,
                rul_cap
            )

            all_metrics.append(results)

            all_predictions.append(report)

            print(
                f"[{run_number}/{total_runs}] "
                f"Fold {results['Fold']} | "
                f"RMSE: {results['RMSE']:.4f} | "
                f"MAE: {results['MAE']:.4f} | "
                f"Mean NASA: "
                f"{results['Mean_NASA_Score']:.4f} | "
                f"Trees: {results['Number_of_Trees']}"
            )

    fold_metrics_df = pd.DataFrame(
        all_metrics
    )

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    # Verify identical evaluation observations
    # across all experiments.
    reference = pd.read_csv(
        REPORTS_DIR
        / subset
        / "cross_validation"
        / "all_evaluation_points.csv"
    )

    expected = (
        reference[
            ["fold_id", "engine_id", "cycle", "RUL"]
        ]
        .rename(columns={
            "fold_id": "Fold",
            "RUL": "Actual_RUL"
        })
        .sort_values(
            ["Fold", "engine_id", "cycle"]
        )
        .reset_index(drop=True)
    )

    for experiment, group in predictions_df.groupby(
        "Experiment"
    ):

        actual = (
            group[[
                "Fold",
                "engine_id",
                "cycle",
                "Actual_RUL"
            ]]
            .sort_values(
                ["Fold", "engine_id", "cycle"]
            )
            .reset_index(drop=True)
        )

        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_dtype=False
        )

    summary_df = summarize_experiments(
        predictions_df,
        fold_metrics_df
    )

    range_df = summarize_rul_ranges(
        predictions_df
    )

    fold_metrics_df.to_csv(
        output_dir / "fold_metrics.csv",
        index=False
    )

    predictions_df.to_csv(
        output_dir / "out_of_fold_predictions.csv",
        index=False
    )

    summary_df.to_csv(
        output_dir / "experiment_comparison.csv",
        index=False
    )

    range_df.to_csv(
        output_dir / "rul_range_metrics.csv",
        index=False
    )

    save_comparison_plots(
        summary_df,
        range_df,
        predictions_df,
        figure_dir
    )

    best = summary_df.iloc[0]

    baseline = summary_df[
        summary_df["Experiment"] == "Cap_125"
    ].iloc[0]

    improvement = (
        (baseline["RMSE"] - best["RMSE"])
        / baseline["RMSE"]
        * 100
    )

    metadata = {
        "subset": subset,

        "random_state": RANDOM_STATE,

        "rul_caps": list(RUL_CAPS),

        "n_folds": len(folds),

        "experiment_fold_runs": total_runs,

        "total_model_fits": total_runs * 2,

        "evaluation_target": "Uncapped RUL",

        "selection_metric": "Pooled out-of-fold RMSE",

        "inner_stopping_fraction": 0.20,

        "window_size": 10,

        "model_parameters": DEFAULT_PARAMS,

        "best_rmse_candidate": best["Experiment"],

        "best_rmse": float(best["RMSE"]),

        "cap_125_rmse": float(baseline["RMSE"]),

        "rmse_improvement_percent": float(
            improvement
        ),

        "total_runtime_seconds": (
            time.perf_counter() - start_time
        )
    }

    with open(
        output_dir / "experiment_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n--- Experiment Leaderboard ---")

    columns = [
        "Experiment",
        "MAE",
        "RMSE",
        "Mean_NASA_Score",
        "R2",
        "Prediction_Bias",
        "Late_Prediction_Rate",
        "Fold_RMSE_Std"
    ]

    print(
        summary_df[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nBest RMSE candidate:")

    print(best["Experiment"])

    print(
        f"Cap_125 RMSE: "
        f"{baseline['RMSE']:.4f}"
    )

    print(
        f"Best RMSE: "
        f"{best['RMSE']:.4f}"
    )

    print(
        f"RMSE improvement: "
        f"{improvement:.2f}%"
    )

    print(
        f"Total predictions: "
        f"{len(predictions_df)}"
    )

    print(
        f"Total runtime: "
        f"{metadata['total_runtime_seconds']:.2f}s"
    )

    print("\nReports saved to:")

    print(output_dir)

    print(
        "\nRUL target experiments "
        "completed successfully!"
    )

    return summary_df, predictions_df


if __name__ == "__main__":

    run_rul_target_experiment("FD001")
