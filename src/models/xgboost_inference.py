
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from src.preprocessing.data_loader import (
    COLUMNS,
    load_dataset,
)

from src.preprocessing.advanced_pipeline import (
    AdvancedPreprocessingPipeline,
)

from src.models.final_xgboost import (
    calculate_file_hash,
)

from src.models.rul_target_experiment import (
    clip_predictions,
)


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "FD001"
    / "final_xgboost"
)

REQUIRED_ARTIFACTS = {
    "model": "xgboost_model.json",
    "scaler": "preprocessing/scaler.joblib",
    "preprocessing_config": (
        "preprocessing/preprocessing_config.json"
    ),
}

PREDICTION_COLUMNS = [
    "engine_id",
    "cycle",
    "Raw_Predicted_RUL",
    "Predicted_RUL",
]


# --------------------------------------------------
# Metadata loading
# --------------------------------------------------

def load_model_metadata(model_dir):

    model_dir = Path(model_dir)

    metadata_path = (
        model_dir / "model_metadata.json"
    )

    if not metadata_path.is_file():
        raise FileNotFoundError(metadata_path)

    with open(
        metadata_path,
        "r",
        encoding="utf-8",
    ) as file:

        metadata = json.load(file)

    if not isinstance(metadata, dict):
        raise ValueError("Invalid model metadata.")

    required_fields = {
        "model_name",
        "model_version",
        "dataset",
        "feature_configuration",
        "number_of_features",
        "model_features",
        "selected_sensors",
        "constant_sensors",
        "rul_cap",
        "number_of_trees",
        "artifact_hashes",
        "artifact_status",
    }

    missing = required_fields - set(metadata)

    if missing:
        raise ValueError(
            f"Missing metadata fields: {sorted(missing)}"
        )

    if metadata["dataset"] != "FD001":
        raise ValueError("Unsupported model dataset.")

    if metadata["feature_configuration"] != "F5":
        raise ValueError(
            "Unexpected feature configuration."
        )

    if metadata["rul_cap"] != 175:
        raise ValueError("Unexpected RUL cap.")

    features = metadata["model_features"]

    if not isinstance(features, list):
        raise ValueError("Invalid model feature list.")

    if not all(
        isinstance(feature, str) and feature
        for feature in features
    ):
        raise ValueError("Invalid feature names.")

    if len(features) != metadata["number_of_features"]:
        raise ValueError("Metadata feature count mismatch.")

    if len(features) != 76:
        raise ValueError("Expected 76 model features.")

    if len(features) != len(set(features)):
        raise ValueError("Duplicate model features.")

    tree_count = metadata["number_of_trees"]

    if (
        isinstance(tree_count, bool)
        or not isinstance(tree_count, int)
        or tree_count <= 0
    ):
        raise ValueError("Invalid model tree count.")

    allowed_statuses = {
        "TRAINED_PENDING_RELOAD_VERIFICATION",
        "VERIFIED",
    }

    if metadata["artifact_status"] not in allowed_statuses:
        raise ValueError("Invalid model artifact status.")

    return metadata


# --------------------------------------------------
# Artifact integrity verification
# --------------------------------------------------

def verify_artifact_integrity(
    model_dir,
    metadata,
):

    model_dir = Path(model_dir)

    hashes = metadata["artifact_hashes"]

    if not isinstance(hashes, dict):
        raise ValueError("Invalid artifact hashes.")

    verification = {}

    for artifact_name, relative_path in (
        REQUIRED_ARTIFACTS.items()
    ):

        artifact_path = (
            model_dir / relative_path
        )

        if not artifact_path.is_file():
            raise FileNotFoundError(artifact_path)

        expected_hash = hashes.get(
            artifact_name
        )

        if (
            not isinstance(expected_hash, str)
            or len(expected_hash) != 64
        ):
            raise ValueError(
                f"Invalid hash for {artifact_name}."
            )

        actual_hash = calculate_file_hash(
            artifact_path
        )

        if actual_hash != expected_hash:
            raise RuntimeError(
                f"Artifact integrity check failed: "
                f"{artifact_name}"
            )

        verification[artifact_name] = {
            "status": "VERIFIED",
            "sha256": actual_hash,
            "size_bytes": artifact_path.stat().st_size,
        }

    return verification


# --------------------------------------------------
# Raw inference input validation
# --------------------------------------------------

def validate_inference_input(raw_df):

    if not isinstance(raw_df, pd.DataFrame):
        raise TypeError(
            "Inference input must be a pandas DataFrame."
        )

    if raw_df.empty:
        raise ValueError(
            "Inference input cannot be empty."
        )

    if raw_df.columns.duplicated().any():
        raise ValueError(
            "Duplicate input column names."
        )

    required_columns = list(COLUMNS)

    missing = set(required_columns) - set(
        raw_df.columns
    )

    if missing:
        raise ValueError(
            f"Missing input columns: {sorted(missing)}"
        )

    unexpected = set(raw_df.columns) - set(
        required_columns
    )

    if unexpected:
        raise ValueError(
            f"Unexpected input columns: {sorted(unexpected)}"
        )

    validated = raw_df[
        required_columns
    ].copy()

    for column in required_columns:

        dtype = validated[column].dtype

        if (
            not pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)
        ):
            raise ValueError(
                f"Column {column} must contain real numbers."
            )

    if validated.isna().any().any():
        raise ValueError(
            "Inference input contains missing values."
        )

    if not np.isfinite(
        validated.to_numpy(dtype=np.float64)
    ).all():
        raise ValueError(
            "Inference input contains non-finite values."
        )

    for column in ["engine_id", "cycle"]:

        values = validated[column].to_numpy(
            dtype=np.float64
        )

        if np.any(values <= 0):
            raise ValueError(
                f"{column} must be positive."
            )

        if np.any(values != np.floor(values)):
            raise ValueError(
                f"{column} must contain integers."
            )

        if np.any(values >= 2**63):
            raise ValueError(
                f"{column} exceeds supported integer range."
            )

        validated[column] = (
            validated[column].astype(np.int64)
        )

    if validated.duplicated(
        ["engine_id", "cycle"]
    ).any():
        raise ValueError(
            "Duplicate engine-cycle observations."
        )

    validated = validated.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    # F5 requires the initial sensor observation
    # to calculate initial-deviation features.
    for engine_id, group in validated.groupby(
        "engine_id",
        sort=False,
    ):

        actual_cycles = group[
            "cycle"
        ].to_numpy()

        expected_cycles = np.arange(
            1,
            len(group) + 1,
        )

        if not np.array_equal(
            actual_cycles,
            expected_cycles,
        ):
            raise ValueError(
                f"Engine {engine_id} must have a complete "
                f"observed history beginning at cycle 1."
            )

    return validated


# --------------------------------------------------
# Prediction validation
# --------------------------------------------------

def validate_prediction_output(
    raw_predictions,
    expected_count,
    rul_cap,
):

    raw_predictions = np.asarray(
        raw_predictions,
        dtype=np.float64,
    )

    if raw_predictions.shape != (expected_count,):
        raise RuntimeError(
            "Unexpected model prediction dimensions."
        )

    if not np.isfinite(raw_predictions).all():
        raise RuntimeError(
            "Model generated non-finite predictions."
        )

    predictions = clip_predictions(
        raw_predictions,
        rul_cap,
    )

    if not np.isfinite(predictions).all():
        raise RuntimeError(
            "Invalid postprocessed predictions."
        )

    if np.any(predictions < 0):
        raise RuntimeError(
            "Negative RUL predictions."
        )

    if np.any(predictions > rul_cap):
        raise RuntimeError(
            "RUL prediction cap exceeded."
        )

    return predictions


# --------------------------------------------------
# XGBoost inference engine
# --------------------------------------------------

class XGBoostInferenceEngine:

    def __init__(
        self,
        model_dir=DEFAULT_MODEL_DIR,
    ):

        self.model_dir = Path(
            model_dir
        ).resolve()

        self.metadata = None

        self.pipeline = None

        self.model = None

        self.model_features = None

        self.rul_cap = None

        self.artifact_verification = None

        self.load_time_seconds = None

        self.is_loaded = False

        self.load()


    def load(self):

        start_time = time.perf_counter()

        self.is_loaded = False

        self.metadata = load_model_metadata(
            self.model_dir
        )

        # Verify files before deserializing them.
        self.artifact_verification = (
            verify_artifact_integrity(
                self.model_dir,
                self.metadata,
            )
        )

        self.pipeline = (
            AdvancedPreprocessingPipeline.load(
                self.model_dir / "preprocessing"
            )
        )

        self.model = XGBRegressor()

        self.model.load_model(
            str(
                self.model_dir
                / "xgboost_model.json"
            )
        )

        self.model_features = list(
            self.metadata["model_features"]
        )

        self.rul_cap = int(
            self.metadata["rul_cap"]
        )

        self.verify_model_compatibility()

        self.load_time_seconds = (
            time.perf_counter() - start_time
        )

        self.is_loaded = True

        return self


    def verify_model_compatibility(self):

        pipeline_features = list(
            self.pipeline.get_model_features()
        )

        if pipeline_features != self.model_features:
            raise RuntimeError(
                "Preprocessing feature order mismatch."
            )

        if self.pipeline.rul_cap != self.rul_cap:
            raise RuntimeError(
                "Preprocessing RUL cap mismatch."
            )

        if (
            self.pipeline.feature_config.name
            != self.metadata["feature_configuration"]
        ):
            raise RuntimeError(
                "Preprocessing configuration mismatch."
            )

        if list(
            self.pipeline.selected_sensors
        ) != self.metadata["selected_sensors"]:
            raise RuntimeError(
                "Selected sensor metadata mismatch."
            )

        if list(
            self.pipeline.constant_sensors
        ) != self.metadata["constant_sensors"]:
            raise RuntimeError(
                "Constant sensor metadata mismatch."
            )

        booster = self.model.get_booster()

        if booster.feature_names != self.model_features:
            raise RuntimeError(
                "XGBoost feature order mismatch."
            )

        if booster.num_features() != len(
            self.model_features
        ):
            raise RuntimeError(
                "XGBoost feature count mismatch."
            )

        if (
            booster.num_boosted_rounds()
            != self.metadata["number_of_trees"]
        ):
            raise RuntimeError(
                "XGBoost tree count mismatch."
            )


    def ensure_loaded(self):

        if not self.is_loaded:
            raise RuntimeError(
                "Inference engine has not been loaded."
            )


    def transform_input(self, raw_df):

        self.ensure_loaded()

        validated = validate_inference_input(
            raw_df
        )

        processed = self.pipeline.transform(
            validated,
            include_rul=False,
        )

        if len(processed) != len(validated):
            raise RuntimeError(
                "Preprocessing changed observation count."
            )

        pd.testing.assert_frame_equal(
            processed[
                ["engine_id", "cycle"]
            ].reset_index(drop=True),
            validated[
                ["engine_id", "cycle"]
            ].reset_index(drop=True),
            check_dtype=False,
        )

        if {"RUL", "RUL_capped"}.intersection(
            processed.columns
        ):
            raise RuntimeError(
                "Unexpected target columns in inference data."
            )

        missing = set(
            self.model_features
        ) - set(processed.columns)

        if missing:
            raise RuntimeError(
                f"Missing engineered features: {sorted(missing)}"
            )

        features = processed[
            self.model_features
        ].copy()

        if not np.isfinite(
            features.to_numpy(dtype=np.float64)
        ).all():
            raise RuntimeError(
                "Non-finite engineered features."
            )

        return processed, features


    def predict(self, raw_df):

        processed, features = (
            self.transform_input(raw_df)
        )

        raw_predictions = np.asarray(
            self.model.predict(features),
            dtype=np.float64,
        )

        predictions = validate_prediction_output(
            raw_predictions=raw_predictions,
            expected_count=len(processed),
            rul_cap=self.rul_cap,
        )

        result = processed[
            ["engine_id", "cycle"]
        ].copy()

        result["Raw_Predicted_RUL"] = (
            raw_predictions
        )

        result["Predicted_RUL"] = predictions

        return result[
            PREDICTION_COLUMNS
        ].reset_index(drop=True)


    def predict_latest(self, raw_df):

        predictions = self.predict(
            raw_df
        )

        latest = predictions.groupby(
            "engine_id",
            sort=True,
        ).tail(1)

        return latest.sort_values(
            "engine_id"
        ).reset_index(drop=True)


    def predict_engine(
        self,
        raw_df,
        engine_id,
    ):

        if not isinstance(raw_df, pd.DataFrame):
            raise TypeError(
                "Expected a pandas DataFrame."
            )

        if "engine_id" not in raw_df.columns:
            raise ValueError(
                "Missing engine_id column."
            )

        if (
            isinstance(engine_id, (bool, np.bool_))
            or not isinstance(
                engine_id,
                (int, np.integer),
            )
            or engine_id <= 0
        ):
            raise ValueError(
                "Engine ID must be a positive integer."
            )

        selected = raw_df.loc[
            raw_df["engine_id"] == engine_id
        ].copy()

        if selected.empty:
            raise ValueError(
                f"Engine {engine_id} was not found."
            )

        return self.predict_latest(
            selected
        )


    def get_model_info(self):

        self.ensure_loaded()

        return {
            "model_name": self.metadata["model_name"],
            "model_version": self.metadata["model_version"],
            "dataset": self.metadata["dataset"],
            "feature_configuration": (
                self.metadata["feature_configuration"]
            ),
            "number_of_features": len(
                self.model_features
            ),
            "number_of_trees": (
                self.metadata["number_of_trees"]
            ),
            "rul_cap": self.rul_cap,
            "artifact_status": (
                self.metadata["artifact_status"]
            ),
            "load_time_seconds": self.load_time_seconds,
        }


# --------------------------------------------------
# Inference verification
# --------------------------------------------------

def run_inference_verification():

    print("\n--- XGBoost Inference Verification ---")

    print("\nLoading serialized model...")

    engine = XGBoostInferenceEngine()

    for artifact_name, verification in (
        engine.artifact_verification.items()
    ):

        print(
            f"{artifact_name}: "
            f"{verification['status']}"
        )

    print("\n--- Model Information ---")

    print(
        json.dumps(
            engine.get_model_info(),
            indent=2,
        )
    )

    # Training histories only.
    # Official test data remains untouched.
    raw_df = load_dataset(
        subset="FD001",
        split="train",
    )

    sample = raw_df.loc[
        raw_df["engine_id"].isin([1, 2, 3])
        & (raw_df["cycle"] <= 100)
    ].copy()

    print("\nRunning batch inference...")

    start_time = time.perf_counter()

    predictions = engine.predict(
        sample
    )

    inference_time = (
        time.perf_counter() - start_time
    )

    if len(predictions) != len(sample):
        raise RuntimeError(
            "Unexpected prediction count."
        )

    print(
        f"Input observations: {len(sample)}"
    )

    print(
        f"Output predictions: {len(predictions)}"
    )

    print(
        f"Prediction range: "
        f"{predictions['Predicted_RUL'].min():.4f} "
        f"to "
        f"{predictions['Predicted_RUL'].max():.4f}"
    )

    print(
        f"End-to-end inference time: "
        f"{inference_time:.6f}s"
    )

    print("\n--- Latest Predictions ---")

    latest = engine.predict_latest(
        sample
    )

    if len(latest) != sample["engine_id"].nunique():
        raise RuntimeError(
            "Incorrect latest prediction count."
        )

    print(
        latest.to_string(index=False)
    )

    print("\nVerifying single-engine consistency...")

    single = engine.predict_engine(
        sample,
        engine_id=1,
    )

    expected = latest.loc[
        latest["engine_id"] == 1
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        single,
        expected,
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )

    print("Single-engine consistency: PASSED")

    print("\nVerifying temporal causality...")

    full_history = sample.loc[
        sample["engine_id"] == 1
    ].copy()

    prefix = full_history.loc[
        full_history["cycle"] <= 50
    ].copy()

    full_predictions = engine.predict(
        full_history
    )

    prefix_predictions = engine.predict(
        prefix
    )

    expected_prefix = full_predictions.loc[
        full_predictions["cycle"] <= 50
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        prefix_predictions,
        expected_prefix,
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )

    print("Temporal causality: PASSED")

    print("\nVerifying input order independence...")

    shuffled = sample.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    shuffled_predictions = engine.predict(
        shuffled
    )

    pd.testing.assert_frame_equal(
        predictions,
        shuffled_predictions,
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )

    print("Input order independence: PASSED")

    print("\nVerifying repeated model loading...")

    second_engine = XGBoostInferenceEngine()

    repeated_predictions = second_engine.predict(
        sample
    )

    pd.testing.assert_frame_equal(
        predictions,
        repeated_predictions,
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )

    print("Repeated model loading: PASSED")

    print("\nVerifying invalid input rejection...")

    invalid_inputs = {
        "Empty input": sample.iloc[:0],
        "Missing sensor": sample.drop(
            columns=["sensor_2"]
        ),
        "Duplicate observation": pd.concat(
            [sample, sample.iloc[[0]]],
            ignore_index=True,
        ),
        "Incomplete history": sample.loc[
            ~(
                (sample["engine_id"] == 1)
                & (sample["cycle"] == 1)
            )
        ],
        "Unexpected target column": sample.assign(
            RUL=100
        ),
        "Non-finite sensor": sample.assign(
            sensor_2=np.inf
        ),
    }

    for name, invalid_df in invalid_inputs.items():

        try:

            engine.predict(invalid_df)

        except (ValueError, TypeError):

            print(f"{name}: PASSED")

        else:

            raise RuntimeError(
                f"Invalid input was accepted: {name}"
            )

    print(
        "\nAll inference verification checks passed."
    )

    print("Official test evaluated: NO")

    return predictions


if __name__ == "__main__":

    run_inference_verification()
