
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import sklearn
import xgboost

from xgboost import XGBRegressor

from src.preprocessing.data_loader import load_dataset

from src.preprocessing.advanced_pipeline import (
    AdvancedPreprocessingPipeline,
)

from src.models.rul_target_experiment import (
    prepare_target,
    clip_predictions,
)

from src.models.optuna_optimizer import (
    load_config as load_optimization_config,
)

from src.models.optuna_objective import (
    FoldDataCache,
    json_safe,
)


# --------------------------------------------------
# Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "xgboost_final.yaml"
)

REFINEMENT_CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "xgboost_refinement.yaml"
)

REFINEMENT_REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "FD001"
    / "optuna_refinement"
)


# --------------------------------------------------
# Configuration validation
# --------------------------------------------------

def validate_final_config(config):

    required_sections = {
        "experiment",
        "selection",
        "preprocessing",
        "sample_weighting",
        "model",
        "training",
        "prediction",
        "evaluation",
        "reference_metrics",
        "artifacts",
    }

    missing = required_sections - set(config)

    if missing:
        raise ValueError(
            f"Missing configuration sections: {sorted(missing)}"
        )

    if config["experiment"]["subset"] != "FD001":
        raise ValueError("Expected FD001 dataset.")

    if config["selection"]["source_trial"] != 31:
        raise ValueError("Expected refinement trial 31.")

    if config["selection"]["candidate"] != "B2_W0":
        raise ValueError("Unexpected selected candidate.")

    preprocessing = config["preprocessing"]

    if preprocessing["feature_config"] != "F5":
        raise ValueError("Expected F5 feature configuration.")

    if preprocessing["expected_number_of_features"] != 76:
        raise ValueError("Expected 76 model features.")

    if preprocessing["rul_cap"] != 175:
        raise ValueError("Expected RUL cap of 175.")

    weighting = config["sample_weighting"]

    if weighting["configuration"] != "W0":
        raise ValueError("Expected W0 weighting configuration.")

    if weighting["enabled"] is not False:
        raise ValueError("Final training must be unweighted.")

    tree_selection = config["training"]["tree_selection"]

    if (
        tree_selection["method"]
        != "engine_group_cross_validation"
    ):
        raise ValueError("Invalid tree selection method.")

    if tree_selection["number_of_folds"] != 5:
        raise ValueError("Expected five cross-validation folds.")

    if tree_selection["aggregation"] != "median":
        raise ValueError("Expected median tree aggregation.")

    if tree_selection["use_development_engines_only"] is not True:
        raise ValueError("Invalid tree selection data policy.")

    final_fit = config["training"]["final_fit"]

    if final_fit["use_all_training_engines"] is not True:
        raise ValueError("Final fit must use all training engines.")

    if final_fit["early_stopping"] is not False:
        raise ValueError("Final fit must not use early stopping.")

    if final_fit["refit_preprocessing"] is not True:
        raise ValueError("Final preprocessing must be refitted.")

    model_params = config["model"]

    if model_params["objective"] != "reg:squarederror":
        raise ValueError("Unexpected regression objective.")

    if model_params["eval_metric"] != "rmse":
        raise ValueError("Unexpected evaluation metric.")

    if model_params["device"] != "cpu":
        raise ValueError("Expected CPU training.")

    if model_params["n_estimators"] != 3000:
        raise ValueError("Unexpected maximum tree count.")

    if model_params["early_stopping_rounds"] != 100:
        raise ValueError("Unexpected early stopping configuration.")

    if (
        model_params["random_state"]
        != config["experiment"]["random_state"]
    ):
        raise ValueError("Random seed mismatch.")

    prediction = config["prediction"]

    if prediction["minimum_rul"] != 0:
        raise ValueError("Invalid minimum prediction bound.")

    if prediction["maximum_rul"] != preprocessing["rul_cap"]:
        raise ValueError("Prediction cap mismatch.")

    if prediction["clip_predictions"] is not True:
        raise ValueError("Prediction clipping must be enabled.")

    if config["evaluation"]["official_test_evaluation"] is not False:
        raise ValueError(
            "Official test evaluation is not permitted yet."
        )

    return config


def load_final_config(config_path=CONFIG_PATH):

    config_path = Path(config_path)

    if not config_path.is_file():
        raise FileNotFoundError(config_path)

    with open(
        config_path,
        "r",
        encoding="utf-8",
    ) as file:

        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid YAML configuration.")

    return validate_final_config(config)


# --------------------------------------------------
# Artifact utilities
# --------------------------------------------------

def resolve_project_path(path):

    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


def calculate_file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def calculate_dataframe_hash(df):

    digest = hashlib.sha256()

    schema = {
        "columns": list(df.columns),
        "dtypes": [
            str(dtype)
            for dtype in df.dtypes
        ],
        "shape": list(df.shape),
    }

    digest.update(
        json.dumps(
            schema,
            sort_keys=True,
        ).encode("utf-8")
    )

    row_hashes = pd.util.hash_pandas_object(
        df,
        index=False,
    )

    digest.update(
        row_hashes.to_numpy().tobytes()
    )

    return digest.hexdigest()


def save_json(data, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            json_safe(data),
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(path)


# --------------------------------------------------
# Verify development data and source trial
# --------------------------------------------------

def verify_selection_source(config):

    import optuna

    from optuna.trial import TrialState

    optimization_config = load_optimization_config(
        REFINEMENT_CONFIG_PATH
    )

    cache = FoldDataCache(
        optimization_config
    )

    try:

        expected_fingerprint = config[
            "selection"
        ]["data_fingerprint"]

        if cache.fingerprint != expected_fingerprint:
            raise RuntimeError(
                "Development data fingerprint mismatch."
            )

        database_path = resolve_project_path(
            optimization_config["study"]["storage_path"]
        )

        if not database_path.is_file():
            raise FileNotFoundError(database_path)

        study = optuna.load_study(
            study_name=config["selection"]["source_study"],
            storage=f"sqlite:///{database_path.as_posix()}",
        )

        if (
            study.user_attrs.get("data_fingerprint")
            != expected_fingerprint
        ):
            raise RuntimeError(
                "Source study fingerprint mismatch."
            )

        trial_number = config[
            "selection"
        ]["source_trial"]

        matching_trials = [
            trial
            for trial in study.get_trials(
                deepcopy=False
            )
            if trial.number == trial_number
        ]

        if len(matching_trials) != 1:
            raise RuntimeError(
                "Selected source trial was not found."
            )

        trial = matching_trials[0]

        if trial.state != TrialState.COMPLETE:
            raise RuntimeError(
                "Selected source trial is not complete."
            )

        if trial.params.get("feature_config") != "F5":
            raise RuntimeError(
                "Source trial feature configuration mismatch."
            )

        if trial.params.get("rul_cap") != 175:
            raise RuntimeError(
                "Source trial RUL cap mismatch."
            )

        effective_parameters = trial.user_attrs.get(
            "effective_model_parameters"
        )

        if not isinstance(effective_parameters, dict):
            raise RuntimeError(
                "Source trial parameters are missing."
            )

        if effective_parameters != config["model"]:
            raise RuntimeError(
                "Final hyperparameters differ from source trial."
            )

        np.testing.assert_allclose(
            trial.value,
            config["reference_metrics"]["rmse"],
            rtol=1e-6,
            atol=1e-6,
        )

        development_ids = sorted(
            int(engine_id)
            for engine_id
            in cache.development["engine_id"].unique()
        )

        expected_fold_ids = sorted(
            int(fold["fold_id"])
            for fold in cache.folds
        )

        if len(development_ids) != 80:
            raise RuntimeError(
                "Unexpected development engine count."
            )

        print("Development fingerprint: VERIFIED")
        print("Source trial parameters: VERIFIED")

        return {
            "data_fingerprint": cache.fingerprint,
            "source_trial": trial_number,
            "source_study": study.study_name,
            "source_objective_value": float(trial.value),
            "development_engine_ids": development_ids,
            "expected_fold_ids": expected_fold_ids,
        }

    finally:

        cache.clear()


# --------------------------------------------------
# Select final number of trees
# --------------------------------------------------

def select_final_tree_count(
    config,
    expected_fold_ids,
):

    trial_number = config[
        "selection"
    ]["source_trial"]

    metrics_path = (
        REFINEMENT_REPORT_DIR
        / "trials"
        / f"trial_{trial_number:05d}"
        / "fold_metrics.csv"
    )

    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)

    fold_metrics = pd.read_csv(
        metrics_path
    )

    required_columns = {
        "Fold",
        "Number_of_Trees",
        "RMSE",
    }

    missing = required_columns - set(
        fold_metrics.columns
    )

    if missing:
        raise ValueError(
            f"Missing fold metrics: {sorted(missing)}"
        )

    expected_count = config[
        "training"
    ]["tree_selection"]["number_of_folds"]

    if len(fold_metrics) != expected_count:
        raise ValueError("Unexpected number of folds.")

    if fold_metrics["Fold"].duplicated().any():
        raise ValueError("Duplicate fold records.")

    actual_fold_ids = sorted(
        fold_metrics["Fold"].tolist()
    )

    if actual_fold_ids != expected_fold_ids:
        raise ValueError("Unexpected fold identifiers.")

    fold_metrics = fold_metrics.sort_values(
        "Fold"
    ).reset_index(drop=True)

    tree_counts = fold_metrics[
        "Number_of_Trees"
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(tree_counts).all():
        raise ValueError("Non-finite tree counts.")

    if np.any(tree_counts != np.floor(tree_counts)):
        raise ValueError("Tree counts must be integers.")

    if np.any(tree_counts <= 0):
        raise ValueError("Tree counts must be positive.")

    if np.any(
        tree_counts > config["model"]["n_estimators"]
    ):
        raise ValueError("Tree count exceeds configured maximum.")

    number_of_trees = int(
        np.median(tree_counts)
    )

    summary = {
        "method": "median",
        "source_trial": trial_number,
        "number_of_folds": len(tree_counts),
        "fold_tree_counts": tree_counts.astype(int).tolist(),
        "minimum_trees": int(tree_counts.min()),
        "maximum_trees": int(tree_counts.max()),
        "mean_trees": float(tree_counts.mean()),
        "median_trees": number_of_trees,
        "source_file_sha256": calculate_file_hash(
            metrics_path
        ),
    }

    return number_of_trees, fold_metrics, summary


# --------------------------------------------------
# Validate full training dataset
# --------------------------------------------------

def validate_full_training_data(
    raw_df,
    development_engine_ids,
):

    if not isinstance(raw_df, pd.DataFrame):
        raise TypeError("Training data must be a DataFrame.")

    if raw_df.empty:
        raise ValueError("Training dataset cannot be empty.")

    required_columns = {
        "engine_id",
        "cycle",
    }

    if not required_columns.issubset(raw_df.columns):
        raise ValueError("Required training columns are missing.")

    if raw_df.duplicated(
        ["engine_id", "cycle"]
    ).any():
        raise ValueError("Duplicate training observations.")

    if not np.isfinite(
        raw_df.to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("Training dataset contains invalid values.")

    engine_ids = set(
        int(engine_id)
        for engine_id in raw_df["engine_id"].unique()
    )

    if len(engine_ids) != 100:
        raise ValueError(
            "Expected 100 FD001 training engines."
        )

    if len(raw_df) != 20631:
        raise ValueError(
            "Expected 20,631 FD001 training observations."
        )

    if not set(development_engine_ids).issubset(engine_ids):
        raise ValueError(
            "Development engines are missing from full training data."
        )

    for engine_id, group in raw_df.groupby("engine_id"):

        cycles = np.sort(
            group["cycle"].to_numpy()
        )

        expected_cycles = np.arange(
            1,
            len(group) + 1,
        )

        if not np.array_equal(
            cycles,
            expected_cycles,
        ):
            raise ValueError(
                f"Incomplete cycle history for engine {engine_id}."
            )

    return {
        "number_of_engines": len(engine_ids),
        "number_of_observations": len(raw_df),
        "development_engines": len(development_engine_ids),
        "additional_training_engines": len(
            engine_ids - set(development_engine_ids)
        ),
        "engine_ids": sorted(engine_ids),
    }


# --------------------------------------------------
# Refit preprocessing on all training engines
# --------------------------------------------------

def prepare_final_training_data(
    raw_df,
    config,
):

    preprocessing_config = config[
        "preprocessing"
    ]

    pipeline = AdvancedPreprocessingPipeline(
        feature_config=preprocessing_config[
            "feature_config"
        ],
        rul_cap=preprocessing_config[
            "rul_cap"
        ],
    )

    processed_df = pipeline.fit_transform(
        raw_df
    )

    features = pipeline.get_model_features()

    expected_features = preprocessing_config[
        "expected_number_of_features"
    ]

    if len(features) != expected_features:
        raise RuntimeError(
            f"Expected {expected_features} features, "
            f"received {len(features)}."
        )

    if len(features) != len(set(features)):
        raise RuntimeError("Duplicate model features.")

    forbidden_features = {
        "engine_id",
        "RUL",
        "RUL_capped",
        "observation_fraction",
        "observed_lifetime_fraction",
        "sample_weight",
        "Sample_Weight",
    }

    if forbidden_features.intersection(features):
        raise RuntimeError(
            "Target leakage detected in model features."
        )

    if len(processed_df) != len(raw_df):
        raise RuntimeError(
            "Preprocessing changed observation count."
        )

    expected_keys = raw_df[
        ["engine_id", "cycle"]
    ].sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    actual_keys = processed_df[
        ["engine_id", "cycle"]
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        actual_keys,
        expected_keys,
        check_dtype=False,
    )

    X_train = processed_df[features]

    y_train = prepare_target(
        processed_df["RUL"].to_numpy(),
        preprocessing_config["rul_cap"],
    )

    if not np.isfinite(
        X_train.to_numpy(dtype=np.float64)
    ).all():
        raise RuntimeError(
            "Non-finite training features."
        )

    if len(X_train) != len(y_train):
        raise RuntimeError(
            "Feature and target dimensions do not match."
        )

    return (
        pipeline,
        processed_df,
        X_train,
        y_train,
    )


# --------------------------------------------------
# Final XGBoost training
# --------------------------------------------------

def train_final_model(
    X_train,
    y_train,
    config,
    number_of_trees,
):

    model_parameters = config["model"].copy()

    maximum_trees = model_parameters[
        "n_estimators"
    ]

    if (
        isinstance(number_of_trees, bool)
        or not isinstance(
            number_of_trees,
            (int, np.integer),
        )
        or not 1 <= number_of_trees <= maximum_trees
    ):
        raise ValueError(
            "Invalid final number of trees."
        )

    model_parameters.pop(
        "early_stopping_rounds",
        None,
    )

    model_parameters["n_estimators"] = int(
        number_of_trees
    )

    model = XGBRegressor(
        **model_parameters
    )

    start_time = time.perf_counter()

    # No evaluation set, early stopping or sample weights.
    model.fit(
        X_train,
        y_train,
        verbose=False,
    )

    training_time = (
        time.perf_counter() - start_time
    )

    booster = model.get_booster()

    actual_trees = booster.num_boosted_rounds()

    if actual_trees != number_of_trees:
        raise RuntimeError(
            "Trained tree count does not match selected count."
        )

    if booster.feature_names != list(X_train.columns):
        raise RuntimeError(
            "Trained model feature order mismatch."
        )

    return model, model_parameters, training_time


# --------------------------------------------------
# Training prediction sanity checks
# --------------------------------------------------

def verify_training_predictions(
    model,
    X_train,
    rul_cap,
):

    raw_predictions = np.asarray(
        model.predict(X_train),
        dtype=np.float64,
    )

    if raw_predictions.shape != (len(X_train),):
        raise RuntimeError(
            "Unexpected prediction dimensions."
        )

    if not np.isfinite(raw_predictions).all():
        raise RuntimeError(
            "Model generated non-finite predictions."
        )

    predictions = clip_predictions(
        raw_predictions,
        rul_cap,
    )

    if np.any(predictions < 0):
        raise RuntimeError("Negative predictions detected.")

    if np.any(predictions > rul_cap):
        raise RuntimeError("Prediction cap exceeded.")

    return {
        "number_of_predictions": len(predictions),
        "minimum_prediction": float(predictions.min()),
        "maximum_prediction": float(predictions.max()),
        "mean_prediction": float(predictions.mean()),
        "all_predictions_finite": True,
        "prediction_bounds_verified": True,
    }


# --------------------------------------------------
# Save final training artifacts
# --------------------------------------------------

def save_final_training_artifacts(
    config,
    pipeline,
    model,
    metadata,
    fold_metrics,
    tree_summary,
):

    artifacts = config["artifacts"]

    model_dir = resolve_project_path(
        artifacts["model_directory"]
    )

    report_dir = resolve_project_path(
        artifacts["report_directory"]
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    preprocessing_dir = (
        model_dir
        / artifacts["preprocessing_directory"]
    )

    pipeline.save(
        preprocessing_dir
    )

    model_path = (
        model_dir
        / artifacts["model_filename"]
    )

    temporary_model_path = (
        model_dir / "xgboost_model.tmp.json"
    )

    model.save_model(
        str(temporary_model_path)
    )

    temporary_model_path.replace(
        model_path
    )

    metadata["artifact_hashes"] = {
        "model": calculate_file_hash(model_path),
        "scaler": calculate_file_hash(
            preprocessing_dir / "scaler.joblib"
        ),
        "preprocessing_config": calculate_file_hash(
            preprocessing_dir / "preprocessing_config.json"
        ),
    }

    metadata["artifact_status"] = (
        "TRAINED_PENDING_RELOAD_VERIFICATION"
    )

    save_json(
        metadata,
        model_dir / artifacts["metadata_filename"],
    )

    save_json(
        metadata,
        report_dir / "training_metadata.json",
    )

    save_json(
        tree_summary,
        report_dir / "tree_selection.json",
    )

    fold_metrics.to_csv(
        report_dir / "source_fold_metrics.csv",
        index=False,
    )

    save_json(
        config,
        report_dir / "final_configuration.json",
    )

    return model_dir, report_dir


# --------------------------------------------------
# Complete final training workflow
# --------------------------------------------------

def run_final_training(
    config_path=CONFIG_PATH,
):

    start_time = time.perf_counter()

    config = load_final_config(
        config_path
    )

    print("\n--- Final XGBoost Training ---")

    print(
        f"Selected candidate: "
        f"{config['selection']['candidate']}"
    )

    print(
        f"Feature configuration: "
        f"{config['preprocessing']['feature_config']}"
    )

    print(
        f"RUL cap: "
        f"{config['preprocessing']['rul_cap']}"
    )

    print("\nVerifying selection source...")

    selection_info = verify_selection_source(
        config
    )

    print("\nSelecting final tree count...")

    (
        number_of_trees,
        fold_metrics,
        tree_summary,
    ) = select_final_tree_count(
        config,
        selection_info["expected_fold_ids"],
    )

    print(
        f"Fold tree counts: "
        f"{tree_summary['fold_tree_counts']}"
    )

    print(
        f"Selected number of trees: {number_of_trees}"
    )

    print("\nLoading complete training dataset...")

    raw_df = load_dataset(
        subset=config["experiment"]["subset"],
        split="train",
    )

    raw_df = raw_df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    dataset_info = validate_full_training_data(
        raw_df,
        selection_info["development_engine_ids"],
    )

    print(
        f"Training engines: "
        f"{dataset_info['number_of_engines']}"
    )

    print(
        f"Training observations: "
        f"{dataset_info['number_of_observations']}"
    )

    print("\nRefitting preprocessing pipeline...")

    preprocessing_start = time.perf_counter()

    (
        pipeline,
        processed_df,
        X_train,
        y_train,
    ) = prepare_final_training_data(
        raw_df,
        config,
    )

    preprocessing_time = (
        time.perf_counter() - preprocessing_start
    )

    print(
        f"Training feature matrix: {X_train.shape}"
    )

    print(
        f"Target range: "
        f"{y_train.min():.2f} to {y_train.max():.2f}"
    )

    print(
        f"Preprocessing time: "
        f"{preprocessing_time:.2f}s"
    )

    print("\nTraining final XGBoost model...")

    (
        model,
        model_parameters,
        training_time,
    ) = train_final_model(
        X_train,
        y_train,
        config,
        number_of_trees,
    )

    print(
        f"Training time: {training_time:.2f}s"
    )

    print(
        f"Trained trees: "
        f"{model.get_booster().num_boosted_rounds()}"
    )

    print("\nVerifying training predictions...")

    prediction_checks = verify_training_predictions(
        model,
        X_train,
        config["preprocessing"]["rul_cap"],
    )

    metadata = {
        "model_name": "Engine Health Copilot XGBoost",
        "model_version": config["experiment"]["model_version"],
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "dataset": config["experiment"]["subset"],
        "dataset_split": "train",
        "dataset_sha256": calculate_dataframe_hash(raw_df),
        "selection": selection_info,
        "training_dataset": dataset_info,
        "feature_configuration": config[
            "preprocessing"
        ]["feature_config"],
        "number_of_features": len(X_train.columns),
        "model_features": list(X_train.columns),
        "selected_sensors": list(
            pipeline.selected_sensors
        ),
        "constant_sensors": list(
            pipeline.constant_sensors
        ),
        "rul_cap": config["preprocessing"]["rul_cap"],
        "sample_weighting": "W0",
        "number_of_trees": number_of_trees,
        "model_parameters": model_parameters,
        "tree_selection": tree_summary,
        "prediction_checks": prediction_checks,
        "preprocessing_time_seconds": preprocessing_time,
        "training_time_seconds": training_time,
        "reference_cv_metrics": config["reference_metrics"],
        "official_test_evaluated": False,
        "software_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }

    print("\nSaving final training artifacts...")

    model_dir, report_dir = (
        save_final_training_artifacts(
            config=config,
            pipeline=pipeline,
            model=model,
            metadata=metadata,
            fold_metrics=fold_metrics,
            tree_summary=tree_summary,
        )
    )

    total_runtime = (
        time.perf_counter() - start_time
    )

    print("\n--- Final Training Summary ---")

    print(f"Dataset: {metadata['dataset']}")

    print(
        f"Training engines: "
        f"{dataset_info['number_of_engines']}"
    )

    print(
        f"Training observations: "
        f"{dataset_info['number_of_observations']}"
    )

    print(
        f"Features: {metadata['number_of_features']}"
    )

    print(
        f"Number of trees: {number_of_trees}"
    )

    print(
        f"Prediction range: "
        f"{prediction_checks['minimum_prediction']:.4f} "
        f"to "
        f"{prediction_checks['maximum_prediction']:.4f}"
    )

    print(
        f"Training time: {training_time:.2f}s"
    )

    print(
        f"Total runtime: {total_runtime:.2f}s"
    )

    print(f"Model directory: {model_dir}")

    print(f"Report directory: {report_dir}")

    print("Official test evaluated: NO")

    print(
        "\nFinal XGBoost training completed successfully."
    )

    print(
        "Reload and inference verification pending."
    )

    return metadata


if __name__ == "__main__":

    run_final_training()
