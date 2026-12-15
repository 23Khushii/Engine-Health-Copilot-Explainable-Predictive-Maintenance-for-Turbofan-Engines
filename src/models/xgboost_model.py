
import json
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb

from xgboost import XGBRegressor

from src.evaluation.metrics import (
    evaluate_model,
    generate_error_report,
    print_evaluation_results
)


# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42

N_JOBS = max(
    1,
    min(8, (os.cpu_count() or 2) - 1)
)


DEFAULT_PARAMS = {
    "objective": "reg:squarederror",
    "n_estimators": 2000,
    "learning_rate": 0.03,
    "max_depth": 6,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "gamma": 0.0,
    "tree_method": "hist",
    "device": "cpu",
    "eval_metric": "rmse",
    "early_stopping_rounds": 100,
    "random_state": RANDOM_STATE,
    "n_jobs": N_JOBS,
    "verbosity": 1
}


# --------------------------------------------------
# Data loading
# --------------------------------------------------

def load_xgboost_data(subset="FD001"):
    """Load training and validation datasets."""

    dataset_dir = PROCESSED_DIR / subset

    train_df = pd.read_csv(
        dataset_dir / "train.csv"
    )

    validation_df = pd.read_csv(
        dataset_dir / "validation.csv"
    )

    benchmark_df = pd.read_csv(
        dataset_dir / "validation_benchmark.csv"
    )

    config_path = (
        MODELS_DIR
        / subset
        / "preprocessing"
        / "preprocessing_config.json"
    )

    with open(
        config_path,
        "r",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    return (
        train_df,
        validation_df,
        benchmark_df,
        config
    )


# --------------------------------------------------
# Data integrity and leakage checks
# --------------------------------------------------

def validate_model_data(
    train_df,
    validation_df,
    benchmark_df,
    feature_columns,
    rul_cap
):
    """Verify datasets before model training."""

    forbidden_features = {
        "engine_id",
        "RUL",
        "RUL_capped"
    }

    leaked_features = (
        forbidden_features
        .intersection(feature_columns)
    )

    if leaked_features:

        raise ValueError(
            f"Forbidden model features: "
            f"{leaked_features}"
        )

    if not feature_columns:

        raise ValueError(
            "Feature list cannot be empty"
        )

    if len(feature_columns) != len(
        set(feature_columns)
    ):

        raise ValueError(
            "Duplicate model features detected"
        )

    if not np.isfinite(rul_cap) or rul_cap <= 0:

        raise ValueError("Invalid RUL cap")

    required_columns = set(
        feature_columns
    ).union({
        "engine_id",
        "cycle",
        "RUL",
        "RUL_capped"
    })

    datasets = {
        "Training": train_df,
        "Validation": validation_df,
        "Benchmark": benchmark_df
    }

    for name, df in datasets.items():

        if df.empty:

            raise ValueError(
                f"{name} dataset is empty"
            )

        missing = required_columns.difference(
            df.columns
        )

        if missing:

            raise ValueError(
                f"{name} missing columns: "
                f"{missing}"
            )

        if df.duplicated(
            ["engine_id", "cycle"]
        ).any():

            raise ValueError(
                f"{name} contains duplicate "
                "engine-cycle observations"
            )

        values = df[
            feature_columns
        ].to_numpy(dtype=float)

        if not np.isfinite(values).all():

            raise ValueError(
                f"{name} contains invalid "
                "feature values"
            )

        targets = df[
            ["RUL", "RUL_capped"]
        ].to_numpy(dtype=float)

        if not np.isfinite(targets).all():

            raise ValueError(
                f"{name} contains invalid targets"
            )

        if (targets < 0).any():

            raise ValueError(
                f"{name} contains negative RUL"
            )

        expected_capped = np.minimum(
            df["RUL"].to_numpy(),
            rul_cap
        )

        if not np.allclose(
            df["RUL_capped"],
            expected_capped
        ):

            raise ValueError(
                f"{name} contains inconsistent "
                "capped RUL labels"
            )

    train_engines = set(
        train_df["engine_id"]
    )

    validation_engines = set(
        validation_df["engine_id"]
    )

    benchmark_engines = set(
        benchmark_df["engine_id"]
    )

    if train_engines.intersection(
        validation_engines
    ):

        raise ValueError(
            "Training-validation engine leakage"
        )

    if train_engines.intersection(
        benchmark_engines
    ):

        raise ValueError(
            "Training-benchmark engine leakage"
        )

    if benchmark_engines != validation_engines:

        raise ValueError(
            "Benchmark engine IDs do not match "
            "validation engine IDs"
        )

    if not benchmark_df["engine_id"].is_unique:

        raise ValueError(
            "Benchmark must contain one "
            "observation per engine"
        )

    # Verify benchmark rows against validation data.
    check_columns = [
        "engine_id",
        "cycle",
        *[
            column
            for column in feature_columns
            if column not in {"engine_id", "cycle"}
        ],
        "RUL",
        "RUL_capped"
    ]

    matched = benchmark_df[
        check_columns
    ].merge(
        validation_df[check_columns],
        on=["engine_id", "cycle"],
        how="left",
        suffixes=("_benchmark", "_validation"),
        indicator=True,
        validate="one_to_one"
    )

    if not matched["_merge"].eq("both").all():

        raise ValueError(
            "Benchmark contains observations "
            "not present in validation data"
        )

    for column in check_columns[2:]:

        if not np.allclose(
            matched[f"{column}_benchmark"],
            matched[f"{column}_validation"]
        ):

            raise ValueError(
                f"Benchmark mismatch: {column}"
            )

    print(
        "Data integrity and leakage checks passed."
    )


# --------------------------------------------------
# Model training
# --------------------------------------------------

def train_xgboost(
    train_df,
    validation_df,
    feature_columns,
    params=None
):
    """Train XGBoost with early stopping."""

    model_params = DEFAULT_PARAMS.copy()

    if params is not None:
        model_params.update(params)

    X_train = train_df[feature_columns]

    y_train = train_df["RUL_capped"]

    X_val = validation_df[feature_columns]

    y_val = validation_df["RUL_capped"]

    model = XGBRegressor(**model_params)

    print("\n--- XGBoost Training ---")

    print("Training rows:", len(X_train))
    print("Validation rows:", len(X_val))
    print("Number of features:", len(feature_columns))
    print("CPU threads:", model_params["n_jobs"])

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train,
        eval_set=[
            (X_train, y_train),
            (X_val, y_val)
        ],
        verbose=100
    )

    training_time = (
        time.perf_counter() - start_time
    )

    print("\n--- Training Summary ---")

    print(
        "Best iteration:",
        model.best_iteration
    )

    print(
        "Best validation RMSE:",
        round(float(model.best_score), 4)
    )

    print(
        f"Training time: "
        f"{training_time:.2f} seconds"
    )

    return model, training_time


# --------------------------------------------------
# Model evaluation
# --------------------------------------------------

def evaluate_xgboost(
    model,
    benchmark_df,
    feature_columns,
    rul_cap,
    training_time
):
    """Evaluate against fixed validation benchmark."""

    X_benchmark = benchmark_df[
        feature_columns
    ]

    y_true = benchmark_df[
        "RUL"
    ].to_numpy()

    y_capped = benchmark_df[
        "RUL_capped"
    ].to_numpy()

    # Warm-up inference.
    model.predict(X_benchmark)

    start_time = time.perf_counter()

    raw_predictions = model.predict(
        X_benchmark
    )

    inference_time = (
        time.perf_counter() - start_time
    )

    predictions = np.clip(
        raw_predictions,
        0,
        rul_cap
    )

    results = evaluate_model(
        y_true,
        predictions
    )

    capped_results = evaluate_model(
        y_capped,
        predictions
    )

    results.update({
        "Capped_MAE": capped_results["MAE"],
        "Capped_RMSE": capped_results["RMSE"],
        "Training_Time_Seconds": training_time,
        "Inference_Time_ms_Per_Sample": (
            inference_time * 1000
            / len(X_benchmark)
        ),
        "Number_of_Features": len(
            feature_columns
        ),
        "Best_Iteration": int(
            model.best_iteration
        ),
        "Number_of_Trees_Used": int(
            model.best_iteration + 1
        )
    })

    error_report = generate_error_report(
        y_true,
        predictions
    )

    error_report.insert(
        0,
        "engine_id",
        benchmark_df["engine_id"].to_numpy()
    )

    error_report.insert(
        1,
        "cycle",
        benchmark_df["cycle"].to_numpy()
    )

    error_report["Raw_Predicted_RUL"] = (
        raw_predictions
    )

    error_report["Actual_Capped_RUL"] = (
        y_capped
    )

    print_evaluation_results(
        results,
        model_name="XGBoost"
    )

    return results, error_report


# --------------------------------------------------
# Feature importance
# --------------------------------------------------

def extract_feature_importance(
    model,
    feature_columns
):
    """Extract gain, weight and coverage importance."""

    # Use only trees selected by early stopping.
    booster = model.get_booster()[
        :model.best_iteration + 1
    ]

    gain = booster.get_score(
        importance_type="gain"
    )

    weight = booster.get_score(
        importance_type="weight"
    )

    cover = booster.get_score(
        importance_type="cover"
    )

    importance_df = pd.DataFrame({
        "Feature": feature_columns,

        "Gain": [
            gain.get(feature, 0.0)
            for feature in feature_columns
        ],

        "Weight": [
            weight.get(feature, 0.0)
            for feature in feature_columns
        ],

        "Cover": [
            cover.get(feature, 0.0)
            for feature in feature_columns
        ]
    })

    total_gain = importance_df["Gain"].sum()

    importance_df["Normalized_Gain"] = (
        importance_df["Gain"] / total_gain
        if total_gain > 0
        else 0.0
    )

    importance_df = (
        importance_df
        .sort_values("Gain", ascending=False)
        .reset_index(drop=True)
    )

    return importance_df


# --------------------------------------------------
# Visualizations
# --------------------------------------------------

def save_training_curve(model, figure_dir):
    """Save training and validation learning curves."""

    history = model.evals_result()

    train_rmse = history[
        "validation_0"
    ]["rmse"]

    validation_rmse = history[
        "validation_1"
    ]["rmse"]

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        train_rmse,
        label="Training RMSE"
    )

    ax.plot(
        validation_rmse,
        label="Validation RMSE"
    )

    ax.axvline(
        model.best_iteration,
        linestyle="--",
        label="Best iteration"
    )

    ax.set_xlabel("Boosting iteration")
    ax.set_ylabel("Capped RUL RMSE")
    ax.set_title("XGBoost Learning Curve")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        figure_dir / "training_curve.png",
        dpi=200
    )

    plt.close(fig)

    return pd.DataFrame({
        "Iteration": np.arange(
            len(train_rmse)
        ),
        "Training_RMSE": train_rmse,
        "Validation_RMSE": validation_rmse
    })


def save_feature_importance_plot(
    importance_df,
    figure_dir,
    top_n=15
):
    """Save top features by gain."""

    top_features = (
        importance_df
        .head(top_n)
        .sort_values("Gain")
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    ax.barh(
        top_features["Feature"],
        top_features["Gain"]
    )

    ax.set_xlabel("Average gain")
    ax.set_title(
        "XGBoost Feature Importance"
    )

    ax.grid(
        axis="x",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(
        figure_dir / "feature_importance.png",
        dpi=200
    )

    plt.close(fig)


def save_prediction_plot(
    error_report,
    figure_dir
):
    """Save actual versus predicted RUL plot."""

    actual = error_report["Actual_RUL"]

    predicted = error_report["Predicted_RUL"]

    maximum = max(
        actual.max(),
        predicted.max()
    )

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.scatter(
        actual,
        predicted,
        alpha=0.8,
        label="Validation engines"
    )

    ax.plot(
        [0, maximum],
        [0, maximum],
        linestyle="--",
        label="Perfect prediction"
    )

    ax.set_xlabel("Actual RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")

    ax.set_title(
        "XGBoost: Actual vs Predicted RUL"
    )

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        figure_dir / "actual_vs_predicted.png",
        dpi=200
    )

    plt.close(fig)


def save_residual_plot(
    error_report,
    figure_dir
):
    """Save prediction residual analysis."""

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.scatter(
        error_report["Actual_RUL"],
        error_report["Prediction_Error"],
        alpha=0.8
    )

    ax.axhline(
        0,
        linestyle="--"
    )

    ax.set_xlabel("Actual RUL (cycles)")

    ax.set_ylabel(
        "Prediction error (predicted - actual)"
    )

    ax.set_title(
        "XGBoost Residual Analysis"
    )

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        figure_dir / "residual_analysis.png",
        dpi=200
    )

    plt.close(fig)


# --------------------------------------------------
# Model serialization
# --------------------------------------------------

def save_model_artifacts(
    model,
    feature_columns,
    benchmark_df,
    rul_cap,
    results,
    model_dir,
    subset
):
    """Save model and verify reload consistency."""

    model_path = (
        model_dir / "xgboost_model.json"
    )

    model.save_model(str(model_path))

    metadata = {
        "model_name": "XGBoost",
        "subset": subset,
        "xgboost_version": xgb.__version__,
        "feature_columns": feature_columns,
        "number_of_features": len(
            feature_columns
        ),
        "training_target": "RUL_capped",
        "evaluation_target": "RUL",
        "rul_cap": rul_cap,
        "prediction_clipping": [0, rul_cap],
        "best_iteration": int(
            model.best_iteration
        ),
        "number_of_trees_used": int(
            model.best_iteration + 1
        ),
        "best_validation_rmse": float(
            model.best_score
        ),
        "model_parameters": model.get_params(),
        "evaluation_results": results
    }

    metadata_path = (
        model_dir / "model_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # Reload model to verify serialization.
    reloaded_model = XGBRegressor()

    reloaded_model.load_model(
        str(model_path)
    )

    X = benchmark_df[feature_columns]

    original_predictions = model.predict(X)

    reloaded_predictions = (
        reloaded_model.predict(X)
    )

    np.testing.assert_allclose(
        original_predictions,
        reloaded_predictions,
        rtol=1e-6,
        atol=1e-6
    )

    print(
        "\nModel serialization verified successfully."
    )


# --------------------------------------------------
# Model comparison
# --------------------------------------------------

def compare_with_previous_models(
    results,
    subset,
    report_dir
):
    """Compare XGBoost with existing baselines."""

    previous_path = (
        REPORTS_DIR
        / subset
        / "linear_models"
        / "combined_model_comparison.csv"
    )

    if not previous_path.exists():

        previous_path = (
            REPORTS_DIR
            / subset
            / "baselines"
            / "baseline_comparison.csv"
        )

    previous_results = pd.read_csv(
        previous_path
    )

    xgboost_results = pd.DataFrame([
        {
            "Model": "XGBoost",
            **results
        }
    ])

    comparison = pd.concat(
        [
            previous_results,
            xgboost_results
        ],
        ignore_index=True
    )

    comparison = (
        comparison
        .sort_values("RMSE")
        .reset_index(drop=True)
    )

    comparison.to_csv(
        report_dir / "model_comparison.csv",
        index=False
    )

    display_columns = [
        "Model",
        "MAE",
        "RMSE",
        "NASA_Score",
        "R2",
        "Prediction_Bias",
        "Late_Prediction_Rate"
    ]

    print("\n--- Combined Model Leaderboard ---")

    print(
        comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    best_previous = previous_results.loc[
        previous_results["RMSE"].idxmin()
    ]

    improvement = (
        (
            best_previous["RMSE"]
            - results["RMSE"]
        )
        / best_previous["RMSE"]
        * 100
    )

    print("\nBest previous model:")

    print(best_previous["Model"])

    print(
        f"RMSE improvement: "
        f"{improvement:.2f}%"
    )

    print(
        "Current best model:",
        comparison.iloc[0]["Model"]
    )

    return comparison


# --------------------------------------------------
# Main execution pipeline
# --------------------------------------------------

def run_xgboost(subset="FD001"):
    """Execute the complete XGBoost workflow."""

    (
        train_df,
        validation_df,
        benchmark_df,
        config
    ) = load_xgboost_data(subset)

    feature_columns = config["model_features"]

    rul_cap = config["rul_cap"]

    model_dir = (
        MODELS_DIR
        / subset
        / "xgboost"
    )

    report_dir = (
        REPORTS_DIR
        / subset
        / "xgboost"
    )

    figure_dir = report_dir / "figures"

    for directory in [
        model_dir,
        report_dir,
        figure_dir
    ]:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

    validate_model_data(
        train_df,
        validation_df,
        benchmark_df,
        feature_columns,
        rul_cap
    )

    model, training_time = train_xgboost(
        train_df,
        validation_df,
        feature_columns
    )

    results, error_report = evaluate_xgboost(
        model,
        benchmark_df,
        feature_columns,
        rul_cap,
        training_time
    )

    error_report.to_csv(
        report_dir / "predictions.csv",
        index=False
    )

    pd.DataFrame([{
        "Model": "XGBoost",
        **results
    }]).to_csv(
        report_dir / "evaluation_metrics.csv",
        index=False
    )

    importance_df = extract_feature_importance(
        model,
        feature_columns
    )

    importance_df.to_csv(
        report_dir / "feature_importance.csv",
        index=False
    )

    print("\n--- Top 15 Features ---")

    print(
        importance_df.head(15)
        .round(4)
        .to_string(index=False)
    )

    training_history = save_training_curve(
        model,
        figure_dir
    )

    training_history.to_csv(
        report_dir / "training_history.csv",
        index=False
    )

    save_feature_importance_plot(
        importance_df,
        figure_dir
    )

    save_prediction_plot(
        error_report,
        figure_dir
    )

    save_residual_plot(
        error_report,
        figure_dir
    )

    save_model_artifacts(
        model,
        feature_columns,
        benchmark_df,
        rul_cap,
        results,
        model_dir,
        subset
    )

    compare_with_previous_models(
        results,
        subset,
        report_dir
    )

    print("\nModel saved to:")
    print(model_dir)

    print("\nReports saved to:")
    print(report_dir)

    print("\nFigures saved to:")
    print(figure_dir)

    print(
        "\nXGBoost training and evaluation "
        "completed successfully!"
    )

    return model, results


if __name__ == "__main__":
    run_xgboost("FD001")
