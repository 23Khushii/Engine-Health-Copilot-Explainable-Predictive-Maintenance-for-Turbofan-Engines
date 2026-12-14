
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

from src.preprocessing.data_loader import (
    load_dataset,
    load_test_rul,
    SENSOR_COLUMNS
)

from src.preprocessing.feature_engineering import (
    engineer_features,
    identify_constant_sensors,
    RUL_CAP,
    WINDOW_SIZE
)

from src.preprocessing.data_splitter import (
    split_by_engine,
    print_split_summary
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


class PreprocessingPipeline:
    """Reusable preprocessing pipeline for C-MAPSS."""

    def __init__(
        self,
        window_size: int = WINDOW_SIZE,
        rul_cap: int = RUL_CAP
    ):
        self.window_size = window_size
        self.rul_cap = rul_cap

        self.constant_sensors = []
        self.selected_sensors = []
        self.feature_columns = []

        self.scaler = StandardScaler()
        self.is_fitted = False

    def build_feature_columns(self):
        """Define model input features."""

        columns = ["cycle"]

        columns.extend(self.selected_sensors)

        for sensor in self.selected_sensors:
            columns.extend([
                f"{sensor}_rolling_mean",
                f"{sensor}_rolling_std",
                f"{sensor}_diff"
            ])

        return columns

    def fit(self, train_df: pd.DataFrame):
        """Fit preprocessing using training data only."""

        self.constant_sensors = (
            identify_constant_sensors(train_df)
        )

        self.selected_sensors = [
            sensor
            for sensor in SENSOR_COLUMNS
            if sensor not in self.constant_sensors
        ]

        self.feature_columns = (
            self.build_feature_columns()
        )

        engineered_df = engineer_features(
            train_df,
            sensors=self.selected_sensors,
            window_size=self.window_size,
            rul_cap=self.rul_cap,
            include_rul=False
        )

        self.scaler.fit(
            engineered_df[self.feature_columns]
        )

        self.is_fitted = True

        return self

    def transform(
        self,
        df: pd.DataFrame,
        include_rul: bool = False
    ) -> pd.DataFrame:
        """Apply fitted preprocessing transformations."""

        if not self.is_fitted:
            raise RuntimeError(
                "Pipeline must be fitted before transformation"
            )

        processed_df = engineer_features(
            df,
            sensors=self.selected_sensors,
            window_size=self.window_size,
            rul_cap=self.rul_cap,
            include_rul=include_rul
        )

        # Preserve original engine IDs and cycle numbers.
        result = processed_df[
            ["engine_id", "cycle"]
        ].copy()

        scaled_features = pd.DataFrame(
            self.scaler.transform(
                processed_df[self.feature_columns]
            ),
            columns=self.feature_columns,
            index=processed_df.index
        )

        # Keep normalized cycle separate from raw cycle.
        scaled_features = scaled_features.rename(
            columns={"cycle": "cycle_scaled"}
        )

        result = pd.concat(
            [result, scaled_features],
            axis=1
        )

        if include_rul:
            result["RUL"] = processed_df["RUL"]
            result["RUL_capped"] = processed_df["RUL_capped"]

        if not np.isfinite(
            result.select_dtypes(include="number").to_numpy()
        ).all():
            raise ValueError(
                "Non-finite values found after preprocessing"
            )

        return result

    def fit_transform(
        self,
        train_df: pd.DataFrame
    ) -> pd.DataFrame:
        """Fit and transform the training dataset."""

        self.fit(train_df)

        return self.transform(
            train_df,
            include_rul=True
        )

    def get_model_features(self):
        """Return model-ready feature column names."""

        return [
            "cycle_scaled" if col == "cycle" else col
            for col in self.feature_columns
        ]

    def save(self, directory: Path):
        """Save fitted preprocessing artifacts."""

        if not self.is_fitted:
            raise RuntimeError(
                "Cannot save an unfitted pipeline"
            )

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            self.scaler,
            directory / "scaler.joblib"
        )

        metadata = {
            "window_size": self.window_size,
            "rul_cap": self.rul_cap,
            "constant_sensors": self.constant_sensors,
            "selected_sensors": self.selected_sensors,
            "feature_columns": self.feature_columns,
            "model_features": self.get_model_features()
        }

        with open(
            directory / "preprocessing_config.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(metadata, file, indent=4)

        print("\nPreprocessing artifacts saved.")

    @classmethod
    def load(cls, directory: Path):
        """Restore a previously fitted pipeline."""

        directory = Path(directory)

        with open(
            directory / "preprocessing_config.json",
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        pipeline = cls(
            window_size=metadata["window_size"],
            rul_cap=metadata["rul_cap"]
        )

        pipeline.constant_sensors = (
            metadata["constant_sensors"]
        )

        pipeline.selected_sensors = (
            metadata["selected_sensors"]
        )

        pipeline.feature_columns = (
            metadata["feature_columns"]
        )

        pipeline.scaler = joblib.load(
            directory / "scaler.joblib"
        )

        pipeline.is_fitted = True

        return pipeline


def run_pipeline(subset: str = "FD001"):
    """Execute the complete preprocessing workflow."""

    print(f"\nProcessing dataset: {subset}")

    # 1. Load raw datasets.
    raw_train = load_dataset(subset, "train")
    raw_test = load_dataset(subset, "test")
    test_rul = load_test_rul(subset)

    # 2. Split official training engines.
    train_df, val_df = split_by_engine(raw_train)

    print_split_summary(train_df, val_df)

    # 3. Fit preprocessing on training engines only.
    pipeline = PreprocessingPipeline()

    train_processed = pipeline.fit_transform(
        train_df
    )

    # 4. Transform validation data.
    val_processed = pipeline.transform(
        val_df,
        include_rul=True
    )

    # 5. Transform test data without generating RUL.
    test_processed = pipeline.transform(
        raw_test,
        include_rul=False
    )

    # 6. Extract final observed cycle of each test engine.
    test_last_cycle = (
        test_processed
        .groupby("engine_id")
        .tail(1)
        .reset_index(drop=True)
    )

    if set(test_last_cycle["engine_id"]) != set(
        test_rul["engine_id"]
    ):
        raise ValueError(
            "Test engine IDs and RUL labels do not match"
        )

    test_last_cycle = test_last_cycle.merge(
        test_rul,
        on="engine_id",
        how="left",
        validate="one_to_one"
    )

    if test_last_cycle["RUL"].isna().any():
        raise ValueError("Missing test RUL labels")

    # 7. Create output directories.
    output_dir = PROCESSED_DIR / subset

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 8. Save processed datasets.
    train_processed.to_csv(
        output_dir / "train.csv",
        index=False
    )

    val_processed.to_csv(
        output_dir / "validation.csv",
        index=False
    )

    test_processed.to_csv(
        output_dir / "test.csv",
        index=False
    )

    test_last_cycle.to_csv(
        output_dir / "test_last_cycle.csv",
        index=False
    )

    # 9. Save fitted preprocessing artifacts.
    pipeline.save(
        MODELS_DIR / subset / "preprocessing"
    )

    # 10. Display results.
    print("\n--- Preprocessing Summary ---")

    print(
        "Selected sensors:",
        pipeline.selected_sensors
    )

    print(
        "Constant sensors:",
        pipeline.constant_sensors
    )

    print(
        "Number of model features:",
        len(pipeline.get_model_features())
    )

    print("\nTraining shape:", train_processed.shape)

    print("Validation shape:", val_processed.shape)

    print("Test shape:", test_processed.shape)

    print(
        "Final-cycle test shape:",
        test_last_cycle.shape
    )

    print("\nMissing values:")

    print(
        "Training:",
        train_processed.isnull().sum().sum()
    )

    print(
        "Validation:",
        val_processed.isnull().sum().sum()
    )

    print(
        "Testing:",
        test_processed.isnull().sum().sum()
    )

    print("\nProcessed datasets saved to:")
    print(output_dir)

    print("\nPreprocessing completed successfully!")


if __name__ == "__main__":
    run_pipeline("FD001")
