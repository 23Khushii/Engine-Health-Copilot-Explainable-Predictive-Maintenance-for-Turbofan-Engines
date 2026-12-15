
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
import xgboost

from src.models.optuna_optimizer import (
    PROJECT_ROOT,
    resolve_project_path,
    suggest_parameters
)

from src.models.feature_experiment import (
    prepare_feature_fold,
    calculate_near_failure_metrics
)

from src.models.rul_target_experiment import (
    load_cv_plan,
    train_experiment_fold
)

from src.evaluation.cross_validation import (
    load_development_data,
    validate_engine_folds
)

from src.evaluation.metrics import (
    evaluate_model
)


OBJECTIVE_VERSION = 1


# --------------------------------------------------
# Data and implementation fingerprint
# --------------------------------------------------

def create_data_fingerprint(
    development,
    cv_config,
    expected_points
):

    hasher = hashlib.sha256()

    for dataframe in (
        development,
        expected_points
    ):

        schema = [
            (str(column), str(dtype))
            for column, dtype in zip(
                dataframe.columns,
                dataframe.dtypes
            )
        ]

        hasher.update(
            json.dumps(schema).encode("utf-8")
        )

        row_hashes = pd.util.hash_pandas_object(
            dataframe,
            index=False
        )

        hasher.update(
            row_hashes.to_numpy().tobytes()
        )

    hasher.update(
        json.dumps(
            cv_config,
            sort_keys=True
        ).encode("utf-8")
    )

    versions = {
        "objective_version": OBJECTIVE_VERSION,
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "optuna": optuna.__version__
    }

    hasher.update(
        json.dumps(
            versions,
            sort_keys=True
        ).encode("utf-8")
    )

    source_files = [
        "src/preprocessing/advanced_features.py",
        "src/preprocessing/advanced_pipeline.py",
        "src/preprocessing/feature_engineering.py",
        "src/models/feature_experiment.py",
        "src/models/rul_target_experiment.py",
        "src/models/xgboost_model.py",
        "src/models/optuna_optimizer.py",
        "src/models/optuna_objective.py",
        "src/evaluation/cross_validation.py",
        "src/evaluation/metrics.py"
    ]

    for filename in source_files:

        path = PROJECT_ROOT / filename

        hasher.update(
            filename.encode("utf-8")
        )

        hasher.update(
            path.read_bytes()
        )

    return hasher.hexdigest()


# --------------------------------------------------
# Persistent study data compatibility
# --------------------------------------------------

def verify_study_data(study, fingerprint):

    saved = study.user_attrs.get(
        "data_fingerprint"
    )

    if saved is None:

        completed = study.get_trials(
            deepcopy=False,
            states=(
                optuna.trial.TrialState.COMPLETE,
                optuna.trial.TrialState.PRUNED
            )
        )

        if completed:

            raise RuntimeError(
                "Existing evaluated trials have "
                "no data fingerprint."
            )

        study.set_user_attr(
            "data_fingerprint",
            fingerprint
        )

        study.set_user_attr(
            "objective_version",
            OBJECTIVE_VERSION
        )

    elif saved != fingerprint:

        raise RuntimeError(
            "Dataset, evaluation plan or source "
            "implementation has changed. "
            "Create a new optimization study."
        )


# --------------------------------------------------
# Cached cross-validation data
# --------------------------------------------------

class FoldDataCache:

    def __init__(self, config):

        self.config = config

        self.subset = config[
            "experiment"
        ]["subset"]

        self.development = (
            load_development_data(self.subset)
        )

        self.cv_config = load_cv_plan(
            self.subset
        )

        self.folds = self.cv_config["folds"]

        expected_folds = config[
            "experiment"
        ]["n_folds"]

        if len(self.folds) != expected_folds:

            raise ValueError(
                "Cross-validation fold count mismatch"
            )

        if self.cv_config["random_state"] != (
            config["experiment"]["random_state"]
        ):

            raise ValueError(
                "Cross-validation random seed mismatch"
            )

        validate_engine_folds(
            self.folds,
            self.development[
                "engine_id"
            ].unique()
        )

        self.expected_points = pd.read_csv(
            PROJECT_ROOT
            / "reports"
            / self.subset
            / "cross_validation"
            / "all_evaluation_points.csv"
        )

        self.validate_evaluation_points()

        self.fingerprint = (
            create_data_fingerprint(
                self.development,
                self.cv_config,
                self.expected_points
            )
        )

        self.cache = {}

        self.cache_enabled = config[
            "artifacts"
        ]["cache_preprocessing"]

    def validate_evaluation_points(self):

        required = {
            "engine_id",
            "cycle",
            "RUL",
            "fold_id"
        }

        missing = required.difference(
            self.expected_points.columns
        )

        if missing:

            raise ValueError(
                f"Missing evaluation columns: {missing}"
            )

        if self.expected_points.empty:

            raise ValueError(
                "Evaluation points are empty"
            )

        if self.expected_points.duplicated(
            ["engine_id", "cycle"]
        ).any():

            raise ValueError(
                "Duplicate evaluation observations"
            )

        expected_ids = set(
            self.development["engine_id"].unique()
        )

        actual_ids = set(
            self.expected_points[
                "engine_id"
            ].unique()
        )

        if expected_ids != actual_ids:

            raise ValueError(
                "Evaluation engine coverage mismatch"
            )

        expected_fold_ids = {
            fold["fold_id"]
            for fold in self.folds
        }

        if set(
            self.expected_points["fold_id"]
        ) != expected_fold_ids:

            raise ValueError(
                "Evaluation fold coverage mismatch"
            )

        for fold in self.folds:

            points = self.expected_points[
                self.expected_points["fold_id"]
                == fold["fold_id"]
            ]

            if set(
                points["engine_id"].unique()
            ) != set(fold["eval_engines"]):

                raise ValueError(
                    "Evaluation fold engine mismatch"
                )

    def get(self, feature_name, fold):

        if feature_name not in self.config[
            "features"
        ]["candidates"]:

            raise ValueError(
                f"Unsupported feature set: {feature_name}"
            )

        key = (
            feature_name,
            fold["fold_id"]
        )

        if key in self.cache:

            return self.cache[key]

        start = time.perf_counter()

        data = prepare_feature_fold(
            self.development,
            fold,
            self.cv_config,
            feature_name
        )

        expected = self.expected_points[
            self.expected_points["fold_id"]
            == fold["fold_id"]
        ]

        verify_fold_predictions(
            data["outer_eval"].rename(
                columns={"RUL": "Actual_RUL"}
            ),
            expected
        )

        if self.cache_enabled:

            self.cache[key] = data

        print(
            f"Prepared {feature_name}, "
            f"fold {fold['fold_id']} | "
            f"Features: "
            f"{len(data['outer_features'])} | "
            f"Time: "
            f"{time.perf_counter() - start:.2f}s",
            flush=True
        )

        return data

    def memory_usage_mb(self):

        total = 0

        for data in self.cache.values():

            for key in (
                "inner_train",
                "inner_stop",
                "outer_train",
                "outer_eval"
            ):

                total += data[key].memory_usage(
                    index=True,
                    deep=True
                ).sum()

        return float(
            total / (1024 ** 2)
        )

    def clear(self):

        self.cache.clear()


# --------------------------------------------------
# Evaluation integrity
# --------------------------------------------------

def verify_fold_predictions(
    predictions,
    expected_points
):

    keys = [
        "engine_id",
        "cycle"
    ]

    if predictions.duplicated(keys).any():

        raise ValueError(
            "Duplicate prediction observations"
        )

    actual = (
        predictions[
            keys + ["Actual_RUL"]
        ]
        .sort_values(keys)
        .reset_index(drop=True)
    )

    expected = (
        expected_points[
            keys + ["RUL"]
        ]
        .rename(
            columns={
                "RUL": "Actual_RUL"
            }
        )
        .sort_values(keys)
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_dtype=False
    )


# --------------------------------------------------
# Trial performance aggregation
# --------------------------------------------------

def aggregate_trial_metrics(
    predictions,
    fold_metrics,
    critical_threshold=25
):

    results = evaluate_model(
        predictions["Actual_RUL"],
        predictions["Predicted_RUL"]
    )

    critical = predictions[
        predictions["Actual_RUL"]
        <= critical_threshold
    ]

    if critical.empty:

        raise ValueError(
            "No near-failure evaluation observations"
        )

    critical_metrics = evaluate_model(
        critical["Actual_RUL"],
        critical["Predicted_RUL"]
    )

    errors = (
        critical["Predicted_RUL"]
        - critical["Actual_RUL"]
    )

    engine_mse = (
        predictions.assign(
            squared_error=(
                predictions["Predicted_RUL"]
                - predictions["Actual_RUL"]
            ) ** 2
        )
        .groupby("engine_id")[
            "squared_error"
        ]
        .mean()
    )

    results.update({

        "Critical_RMSE": (
            critical_metrics["RMSE"]
        ),

        "Critical_MAE": (
            critical_metrics["MAE"]
        ),

        "Critical_Bias": (
            critical_metrics["Prediction_Bias"]
        ),

        "Critical_Late_Rate": (
            critical_metrics[
                "Late_Prediction_Rate"
            ]
        ),

        "Critical_Overprediction_Above_10_Rate": (
            float((errors > 10).mean() * 100)
        ),

        "Critical_Max_Overprediction": (
            float(max(0, errors.max()))
        ),

        "Critical_Observations": len(critical),

        "Unique_Engines": (
            predictions["engine_id"].nunique()
        ),

        "Engine_Balanced_RMSE": (
            float(np.sqrt(engine_mse.mean()))
        ),

        "Fold_RMSE_Mean": (
            float(fold_metrics["RMSE"].mean())
        ),

        "Fold_RMSE_Std": (
            float(
                fold_metrics["RMSE"].std(ddof=1)
            )
            if len(fold_metrics) > 1
            else 0.0
        ),

        "Mean_Number_of_Trees": (
            float(
                fold_metrics[
                    "Number_of_Trees"
                ].mean()
            )
        ),

        "Total_Training_Time_Seconds": (
            float(
                fold_metrics[
                    "Training_Time_Seconds"
                ].sum()
            )
        )
    })

    return results


# --------------------------------------------------
# JSON-safe metadata
# --------------------------------------------------

def json_safe(value):

    if isinstance(value, dict):

        return {
            str(key): json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(item)
            for item in value
        ]

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float):

        if not np.isfinite(value):

            return None

    return value


# --------------------------------------------------
# Save trial-level artifacts
# --------------------------------------------------

def save_trial_artifacts(
    config,
    trial,
    parameters,
    predictions,
    fold_metrics,
    state,
    metrics=None
):

    directory = (
        resolve_project_path(
            config["artifacts"][
                "report_directory"
            ]
        )
        / "trials"
        / f"trial_{trial.number:05d}"
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    if config["artifacts"][
        "save_trial_predictions"
    ]:

        predictions.to_csv(
            directory / "predictions.csv",
            index=False
        )

    if config["artifacts"][
        "save_trial_metrics"
    ]:

        fold_metrics.to_csv(
            directory / "fold_metrics.csv",
            index=False
        )

    metadata = {

        "trial_number": trial.number,

        "state": state,

        "parameters": parameters,

        "completed_folds": len(fold_metrics),

        "prediction_count": len(predictions),

        "metrics": metrics
    }

    path = directory / "trial_metadata.json"

    temporary = directory / "trial_metadata.tmp"

    temporary.write_text(
        json.dumps(
            json_safe(metadata),
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    temporary.replace(path)

    return directory


# --------------------------------------------------
# Optuna cross-validation objective
# --------------------------------------------------

class XGBoostOptimizationObjective:

    def __init__(
        self,
        config,
        fold_cache
    ):

        self.config = config

        self.fold_cache = fold_cache

        self.critical_threshold = config[
            "evaluation"
        ]["critical_rul_threshold"]

    def __call__(self, trial):

        start = time.perf_counter()

        parameters = suggest_parameters(
            trial,
            self.config
        )

        feature_name = parameters[
            "feature_config"
        ]

        rul_cap = parameters["rul_cap"]

        model_parameters = parameters[
            "model_parameters"
        ].copy()

        is_reference = (
            trial.user_attrs.get(
                "trial_purpose"
            )
            == "reference_configuration"
        )

        # Preserve the original reference
        # training budget for reproducibility.

        if is_reference:

            model_parameters[
                "n_estimators"
            ] = 2000

        parameters["model_parameters"] = (
            model_parameters
        )

        trial.set_user_attr(
            "effective_model_parameters",
            json_safe(model_parameters)
        )

        trial.set_user_attr(
            "feature_config",
            feature_name
        )

        trial.set_user_attr(
            "effective_rul_cap",
            rul_cap
        )

        all_predictions = []

        all_fold_metrics = []

        print(
            f"\n--- Trial {trial.number} ---",
            flush=True
        )

        print(
            f"Features: {feature_name} | "
            f"RUL cap: {rul_cap}",
            flush=True
        )

        for step, fold in enumerate(
            self.fold_cache.folds
        ):

            fold_data = self.fold_cache.get(
                feature_name,
                fold
            )

            metrics, predictions = (
                train_experiment_fold(
                    fold_data,
                    rul_cap,
                    params=model_parameters
                )
            )

            expected = (
                self.fold_cache.expected_points
            )

            expected = expected[
                expected["fold_id"]
                == fold["fold_id"]
            ]

            verify_fold_predictions(
                predictions,
                expected
            )

            predicted = predictions[
                "Predicted_RUL"
            ].to_numpy()

            if not np.isfinite(predicted).all():

                raise ValueError(
                    "Non-finite RUL predictions"
                )

            if (predicted < 0).any():

                raise ValueError(
                    "Negative RUL predictions"
                )

            if rul_cap is not None:

                if (predicted > rul_cap).any():

                    raise ValueError(
                        "RUL prediction cap exceeded"
                    )

            predictions["Trial"] = trial.number

            predictions["Feature_Config"] = (
                feature_name
            )

            predictions["RUL_Cap"] = (
                rul_cap
                if rul_cap is not None
                else "uncapped"
            )

            metrics["Trial"] = trial.number

            metrics["Feature_Config"] = (
                feature_name
            )

            all_predictions.append(
                predictions
            )

            all_fold_metrics.append(
                metrics
            )

            combined = pd.concat(
                all_predictions,
                ignore_index=True
            )

            pooled = evaluate_model(
                combined["Actual_RUL"],
                combined["Predicted_RUL"]
            )

            running_rmse = float(
                pooled["RMSE"]
            )

            trial.report(
                running_rmse,
                step=step
            )

            trial.set_user_attr(
                "completed_folds",
                step + 1
            )

            trial.set_user_attr(
                "running_rmse",
                running_rmse
            )

            print(
                f"Fold {fold['fold_id']} | "
                f"RMSE: {metrics['RMSE']:.4f} | "
                f"Pooled RMSE: "
                f"{running_rmse:.4f}",
                flush=True
            )

            # Do not prune the reference trial
            # or an already fully evaluated trial.

            final_fold = (
                step + 1
                == len(self.fold_cache.folds)
            )

            if (
                not is_reference
                and not final_fold
                and trial.should_prune()
            ):

                save_trial_artifacts(
                    self.config,
                    trial,
                    parameters,
                    combined,
                    pd.DataFrame(all_fold_metrics),
                    state="PRUNED"
                )

                raise optuna.TrialPruned(
                    f"Pruned after {step + 1} folds"
                )

        predictions = pd.concat(
            all_predictions,
            ignore_index=True
        )

        fold_metrics = pd.DataFrame(
            all_fold_metrics
        )

        verify_fold_predictions(
            predictions,
            self.fold_cache.expected_points
        )

        results = aggregate_trial_metrics(
            predictions,
            fold_metrics,
            self.critical_threshold
        )

        results["Runtime_Seconds"] = (
            time.perf_counter() - start
        )

        results["Cache_Memory_MB"] = (
            self.fold_cache.memory_usage_mb()
        )

        results = json_safe(results)

        for name, value in results.items():

            trial.set_user_attr(
                name,
                value
            )

        save_trial_artifacts(
            self.config,
            trial,
            parameters,
            predictions,
            fold_metrics,
            state="EVALUATED",
            metrics=results
        )

        print(
            f"Trial {trial.number} | "
            f"RMSE: {results['RMSE']:.4f} | "
            f"MAE: {results['MAE']:.4f} | "
            f"Critical RMSE: "
            f"{results['Critical_RMSE']:.4f} | "
            f"Runtime: "
            f"{results['Runtime_Seconds']:.2f}s",
            flush=True
        )

        return float(results["RMSE"])


# --------------------------------------------------
# Infrastructure verification without training
# --------------------------------------------------

def verify_objective_setup():

    from src.models.optuna_optimizer import (
        load_config
    )

    config = load_config()

    cache = FoldDataCache(config)

    objective = XGBoostOptimizationObjective(
        config,
        cache
    )

    print(
        "\n--- Objective Setup Verification ---"
    )

    print(
        f"Development engines: "
        f"{cache.development['engine_id'].nunique()}"
    )

    print(
        f"Cross-validation folds: "
        f"{len(cache.folds)}"
    )

    print(
        f"Evaluation observations: "
        f"{len(cache.expected_points)}"
    )

    print(
        f"Critical threshold: "
        f"{objective.critical_threshold}"
    )

    print(
        f"Cache enabled: "
        f"{cache.cache_enabled}"
    )

    print(
        f"Data fingerprint: "
        f"{cache.fingerprint}"
    )

    # Prepare only one fold for each feature
    # configuration during this verification.

    first_fold = cache.folds[0]

    for feature_name in config[
        "features"
    ]["candidates"]:

        first = cache.get(
            feature_name,
            first_fold
        )

        second = cache.get(
            feature_name,
            first_fold
        )

        if cache.cache_enabled:

            assert first is second

        print(
            f"{feature_name} cache reuse: PASSED"
        )

        print(
            f"{feature_name} inner features: "
            f"{len(first['inner_features'])}"
        )

        print(
            f"{feature_name} outer features: "
            f"{len(first['outer_features'])}"
        )

    print(
        f"Cached dataframe memory: "
        f"{cache.memory_usage_mb():.2f} MB"
    )

    cache.clear()

    assert not cache.cache

    print(
        "Cache cleanup: PASSED"
    )

    print(
        "\nObjective setup verification passed!"
    )


if __name__ == "__main__":

    verify_objective_setup()
