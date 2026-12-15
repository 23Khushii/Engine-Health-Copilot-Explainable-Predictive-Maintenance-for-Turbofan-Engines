
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    evaluate_model,
    generate_error_report,
    print_evaluation_results
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MODELS_DIR = PROJECT_ROOT / "models"

REPORTS_DIR = PROJECT_ROOT / "reports"


class MeanBaseline:
    """Predict the mean training RUL."""

    def __init__(self):
        self.mean_rul = None

    def fit(self, y_train):

        self.mean_rul = float(
            np.mean(y_train)
        )

        return self

    def predict(self, X):

        if self.mean_rul is None:
            raise RuntimeError(
                "Mean baseline is not fitted"
            )

        return np.full(
            len(X),
            self.mean_rul
        )


class MedianBaseline:
    """Predict the median training RUL."""

    def __init__(self):
        self.median_rul = None

    def fit(self, y_train):

        self.median_rul = float(
            np.median(y_train)
        )

        return self

    def predict(self, X):

        if self.median_rul is None:
            raise RuntimeError(
                "Median baseline is not fitted"
            )

        return np.full(
            len(X),
            self.median_rul
        )


class EngineAgeBaseline:
    """Estimate RUL using average engine lifetime."""

    def __init__(self, rul_cap=125):

        self.rul_cap = rul_cap
        self.mean_lifetime = None

    def fit(self, train_df):

        engine_lifetimes = train_df.groupby(
            "engine_id"
        )["cycle"].max()

        self.mean_lifetime = float(
            engine_lifetimes.mean()
        )

        return self

    def predict(self, X):

        if self.mean_lifetime is None:
            raise RuntimeError(
                "Engine-age baseline is not fitted"
            )

        cycles = X["cycle"].to_numpy()

        predictions = (
            self.mean_lifetime - cycles
        )

        return np.clip(
            predictions,
            0,
            self.rul_cap
        )


def run_baselines(subset="FD001"):
    """Train and evaluate statistical baseline models."""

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

    rul_cap = config["rul_cap"]

    # Capped training target.
    y_train = train_df["RUL_capped"].to_numpy()

    # Actual uncapped validation target.
    y_val = validation_df["RUL"].to_numpy()

    print("\n--- Baseline Training Data ---")

    print("Training rows:", len(train_df))

    print(
        "Training engines:",
        train_df["engine_id"].nunique()
    )

    print(
        "Validation engines:",
        validation_df["engine_id"].nunique()
    )

    print("RUL cap:", rul_cap)

    # Fit baseline models.
    mean_model = MeanBaseline().fit(y_train)

    median_model = MedianBaseline().fit(y_train)

    age_model = EngineAgeBaseline(
        rul_cap=rul_cap
    ).fit(train_df)

    print("\n--- Learned Baseline Parameters ---")

    print(
        f"Mean training RUL: "
        f"{mean_model.mean_rul:.4f}"
    )

    print(
        f"Median training RUL: "
        f"{median_model.median_rul:.4f}"
    )

    print(
        f"Mean engine lifetime: "
        f"{age_model.mean_lifetime:.4f}"
    )

    models = {
        "Mean_Baseline": mean_model,
        "Median_Baseline": median_model,
        "Engine_Age_Baseline": age_model
    }

    output_dir = (
        REPORTS_DIR / subset / "baselines"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    all_results = []

    for model_name, model in models.items():

        predictions = model.predict(
            validation_df
        )

        results = evaluate_model(
            y_val,
            predictions
        )

        print_evaluation_results(
            results,
            model_name=model_name
        )

        all_results.append({
            "Model": model_name,
            **results
        })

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

        error_report.to_csv(
            output_dir / f"{model_name}_predictions.csv",
            index=False
        )

    comparison = pd.DataFrame(all_results)

    comparison = comparison.sort_values(
        "RMSE"
    ).reset_index(drop=True)

    comparison.to_csv(
        output_dir / "baseline_comparison.csv",
        index=False
    )

    parameters = {
        "subset": subset,
        "rul_cap": rul_cap,
        "mean_rul": mean_model.mean_rul,
        "median_rul": median_model.median_rul,
        "mean_engine_lifetime": age_model.mean_lifetime
    }

    with open(
        output_dir / "baseline_parameters.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            parameters,
            file,
            indent=4
        )

    print("\n--- Baseline Model Comparison ---")

    print(
        comparison[
            [
                "Model",
                "MAE",
                "RMSE",
                "NASA_Score",
                "R2",
                "Prediction_Bias",
                "Late_Prediction_Rate"
            ]
        ].round(4).to_string(index=False)
    )

    print(
        "\nBest baseline by RMSE:",
        comparison.iloc[0]["Model"]
    )

    print("\nReports saved to:")
    print(output_dir)

    print(
        "\nBaseline evaluation completed successfully!"
    )


if __name__ == "__main__":
    run_baselines("FD001")
