
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import (
    LinearRegression,
    Ridge
)

from src.evaluation.metrics import (
    evaluate_model,
    generate_error_report,
    print_evaluation_results
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


def load_model_data(subset="FD001"):
    """Load processed datasets and feature configuration."""

    dataset_dir = PROCESSED_DIR / subset

    train_df = pd.read_csv(
        dataset_dir / "train.csv"
    )

    validation_df = pd.read_csv(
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

    return train_df, validation_df, config


def train_and_evaluate(
    model,
    model_name,
    train_df,
    validation_df,
    feature_columns,
    rul_cap,
    model_dir,
    report_dir
):
    """Train, evaluate and save a regression model."""

    X_train = train_df[feature_columns]

    y_train = train_df["RUL_capped"]

    X_val = validation_df[feature_columns]

    y_val = validation_df["RUL"].to_numpy()

    y_val_capped = validation_df[
        "RUL_capped"
    ].to_numpy()

    # Train model.
    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = (
        time.perf_counter() - start_time
    )

    # Generate validation predictions.
    start_time = time.perf_counter()

    raw_predictions = model.predict(X_val)

    inference_time = (
        time.perf_counter() - start_time
    )

    # Constrain predictions to the training target range.
    predictions = np.clip(
        raw_predictions,
        0,
        rul_cap
    )

    # Evaluate against actual uncapped RUL.
    results = evaluate_model(
        y_val,
        predictions
    )

    # Secondary evaluation against capped RUL.
    capped_results = evaluate_model(
        y_val_capped,
        predictions
    )

    results["Capped_MAE"] = capped_results["MAE"]

    results["Capped_RMSE"] = capped_results["RMSE"]

    results["Training_Time_Seconds"] = training_time

    results["Inference_Time_ms_Per_Sample"] = (
        inference_time * 1000 / len(X_val)
    )

    results["Number_of_Features"] = len(
        feature_columns
    )

    print_evaluation_results(
        results,
        model_name=model_name
    )

    # Generate detailed prediction report.
    error_report = generate_error_report(
        y_val,
        predictions
    )

    error_report.insert(
        0,
        "engine_id",
        validation_df["engine_id"].to_numpy()
    )

    error_report.insert(
        1,
        "cycle",
        validation_df["cycle"].to_numpy()
    )

    error_report["Raw_Predicted_RUL"] = (
        raw_predictions
    )

    error_report["Actual_Capped_RUL"] = (
        y_val_capped
    )

    error_report.to_csv(
        report_dir / f"{model_name}_predictions.csv",
        index=False
    )

    # Save feature coefficients.
    coefficients = pd.DataFrame({
        "Feature": feature_columns,
        "Coefficient": model.coef_
    })

    coefficients["Absolute_Coefficient"] = (
        coefficients["Coefficient"].abs()
    )

    coefficients = coefficients.sort_values(
        "Absolute_Coefficient",
        ascending=False
    )

    coefficients.to_csv(
        report_dir / f"{model_name}_coefficients.csv",
        index=False
    )

    print("\nTop 10 absolute coefficients:")

    print(
        coefficients.head(10)
        .round(4)
        .to_string(index=False)
    )

    # Save trained model.
    joblib.dump(
        model,
        model_dir / f"{model_name}.joblib"
    )

    # Save model metadata.
    metadata = {
        "model_name": model_name,
        "feature_columns": feature_columns,
        "number_of_features": len(feature_columns),
        "training_target": "RUL_capped",
        "evaluation_target": "RUL",
        "rul_cap": rul_cap,
        "prediction_clipping": [0, rul_cap],
        "intercept": float(model.intercept_),
        "model_parameters": model.get_params()
    }

    with open(
        model_dir / f"{model_name}_metadata.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    return {
        "Model": model_name,
        **results
    }


def run_linear_models(subset="FD001"):
    """Train and compare linear regression models."""

    train_df, validation_df, config = (
        load_model_data(subset)
    )

    feature_columns = config["model_features"]

    rul_cap = config["rul_cap"]

    sensor_only_features = [
        feature
        for feature in feature_columns
        if feature != "cycle_scaled"
    ]

    model_dir = (
        MODELS_DIR / subset / "linear_models"
    )

    report_dir = (
        REPORTS_DIR / subset / "linear_models"
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n--- Linear Model Training ---")

    print("Training rows:", len(train_df))

    print(
        "Training engines:",
        train_df["engine_id"].nunique()
    )

    print(
        "Validation engines:",
        validation_df["engine_id"].nunique()
    )

    print(
        "All features:",
        len(feature_columns)
    )

    print(
        "Sensor-only features:",
        len(sensor_only_features)
    )

    models = [
        (
            "Linear_Regression",
            LinearRegression(),
            feature_columns
        ),
        (
            "Sensor_Only_Linear",
            LinearRegression(),
            sensor_only_features
        ),
        (
            "Ridge_Regression",
            Ridge(alpha=1.0),
            feature_columns
        )
    ]

    all_results = []

    for model_name, model, features in models:

        results = train_and_evaluate(
            model=model,
            model_name=model_name,
            train_df=train_df,
            validation_df=validation_df,
            feature_columns=features,
            rul_cap=rul_cap,
            model_dir=model_dir,
            report_dir=report_dir
        )

        all_results.append(results)

    linear_comparison = pd.DataFrame(
        all_results
    )

    linear_comparison = (
        linear_comparison
        .sort_values("RMSE")
        .reset_index(drop=True)
    )

    linear_comparison.to_csv(
        report_dir / "linear_model_comparison.csv",
        index=False
    )

    # Load previously generated baseline results.
    baseline_path = (
        REPORTS_DIR
        / subset
        / "baselines"
        / "baseline_comparison.csv"
    )

    baseline_results = pd.read_csv(
        baseline_path
    )

    # Combine statistical and supervised models.
    combined = pd.concat(
        [
            baseline_results,
            linear_comparison
        ],
        ignore_index=True
    )

    combined = (
        combined
        .sort_values("RMSE")
        .reset_index(drop=True)
    )

    combined.to_csv(
        report_dir / "combined_model_comparison.csv",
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

    print("\n--- Linear Model Comparison ---")

    print(
        linear_comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n--- Combined Model Comparison ---")

    print(
        combined[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # Compare best linear model with best baseline.
    best_baseline = baseline_results.loc[
        baseline_results["RMSE"].idxmin()
    ]

    best_linear = linear_comparison.iloc[0]

    rmse_improvement = (
        (
            best_baseline["RMSE"]
            - best_linear["RMSE"]
        )
        / best_baseline["RMSE"]
        * 100
    )

    print("\n--- Performance Improvement ---")

    print(
        "Best statistical baseline:",
        best_baseline["Model"]
    )

    print(
        "Best linear model:",
        best_linear["Model"]
    )

    print(
        f"RMSE improvement: "
        f"{rmse_improvement:.2f}%"
    )

    print("\nModel artifacts saved to:")
    print(model_dir)

    print("\nEvaluation reports saved to:")
    print(report_dir)

    print(
        "\nLinear model evaluation "
        "completed successfully!"
    )


if __name__ == "__main__":
    run_linear_models("FD001")
