
import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import optuna

import src.models.optuna_objective as objective_module

from src.models.optuna_optimizer import (
    load_config
)

from src.models.optuna_objective import (
    create_data_fingerprint,
    verify_study_data,
    FoldDataCache,
    verify_fold_predictions,
    aggregate_trial_metrics,
    json_safe,
    save_trial_artifacts,
    XGBoostOptimizationObjective
)


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def config(tmp_path):

    settings = copy.deepcopy(load_config())

    settings["artifacts"]["report_directory"] = str(
        tmp_path / "reports"
    )

    return settings


@pytest.fixture
def expected_points():

    return pd.DataFrame({
        "engine_id": [1, 1, 2, 2],
        "cycle": [50, 90, 60, 100],
        "RUL": [50, 10, 60, 20],
        "fold_id": [1, 1, 2, 2]
    })


@pytest.fixture
def predictions(expected_points):

    result = expected_points.rename(
        columns={"RUL": "Actual_RUL"}
    ).copy()

    result["Predicted_RUL"] = [
        45.0, 15.0, 70.0, 18.0
    ]

    return result


@pytest.fixture
def fold_metrics():

    return pd.DataFrame({
        "Fold": [1, 2],
        "RMSE": [
            5.0,
            np.sqrt(52)
        ],
        "Number_of_Trees": [100, 150],
        "Training_Time_Seconds": [1.0, 2.0]
    })


@pytest.fixture
def reference_parameters():

    return {
        "feature_config": "F5",
        "rul_cap": 175,
        "learning_rate": 0.03,
        "max_depth": 6,
        "min_child_weight": 5.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "gamma": 0.0,
        "max_bin": 256
    }


@pytest.fixture
def fake_cache(expected_points):

    folds = [
        {
            "fold_id": 1,
            "train_engines": [2],
            "eval_engines": [1]
        },
        {
            "fold_id": 2,
            "train_engines": [1],
            "eval_engines": [2]
        }
    ]

    cache = Mock()

    cache.folds = folds

    cache.expected_points = expected_points

    cache.memory_usage_mb.return_value = 10.0

    cache.get.side_effect = (
        lambda feature_name, fold: {
            "fold_id": fold["fold_id"]
        }
    )

    return cache


@pytest.fixture
def mock_training(monkeypatch, predictions):

    def train(fold_data, rul_cap, params=None):

        fold_id = fold_data["fold_id"]

        report = predictions[
            predictions["fold_id"] == fold_id
        ].copy()

        errors = (
            report["Predicted_RUL"]
            - report["Actual_RUL"]
        )

        metrics = {
            "Fold": fold_id,
            "RMSE": float(
                np.sqrt(np.mean(errors ** 2))
            ),
            "Number_of_Trees": 100,
            "Training_Time_Seconds": 0.1
        }

        return metrics, report

    mocked = Mock(side_effect=train)

    monkeypatch.setattr(
        objective_module,
        "train_experiment_fold",
        mocked
    )

    return mocked


# --------------------------------------------------
# Dataset fingerprint tests
# --------------------------------------------------

def test_data_fingerprint_deterministic(
    expected_points
):

    development = expected_points.copy()

    cv_config = {
        "random_state": 42,
        "n_splits": 2
    }

    first = create_data_fingerprint(
        development,
        cv_config,
        expected_points
    )

    second = create_data_fingerprint(
        development.copy(),
        copy.deepcopy(cv_config),
        expected_points.copy()
    )

    assert first == second

    assert len(first) == 64


def test_fingerprint_detects_data_change(
    expected_points
):

    development = expected_points.copy()

    config = {"random_state": 42}

    original = create_data_fingerprint(
        development,
        config,
        expected_points
    )

    development.loc[0, "RUL"] += 1

    modified = create_data_fingerprint(
        development,
        config,
        expected_points
    )

    assert original != modified


def test_fingerprint_detects_evaluation_change(
    expected_points
):

    development = expected_points.copy()

    config = {"random_state": 42}

    original = create_data_fingerprint(
        development,
        config,
        expected_points
    )

    modified_points = expected_points.copy()

    modified_points.loc[0, "cycle"] += 1

    modified = create_data_fingerprint(
        development,
        config,
        modified_points
    )

    assert original != modified


def test_fingerprint_detects_cv_change(
    expected_points
):

    first = create_data_fingerprint(
        expected_points,
        {"random_state": 42},
        expected_points
    )

    second = create_data_fingerprint(
        expected_points,
        {"random_state": 99},
        expected_points
    )

    assert first != second


# --------------------------------------------------
# Study compatibility tests
# --------------------------------------------------

def test_register_data_fingerprint():

    study = optuna.create_study()

    verify_study_data(study, "fingerprint_a")

    assert study.user_attrs[
        "data_fingerprint"
    ] == "fingerprint_a"


def test_matching_data_fingerprint():

    study = optuna.create_study()

    verify_study_data(study, "fingerprint_a")

    verify_study_data(study, "fingerprint_a")

    assert study.user_attrs[
        "data_fingerprint"
    ] == "fingerprint_a"


def test_reject_changed_data_fingerprint():

    study = optuna.create_study()

    verify_study_data(study, "fingerprint_a")

    with pytest.raises(RuntimeError):

        verify_study_data(
            study,
            "fingerprint_b"
        )


def test_reject_completed_untracked_study():

    study = optuna.create_study()

    study.optimize(
        lambda trial: 10.0,
        n_trials=1
    )

    with pytest.raises(RuntimeError):

        verify_study_data(
            study,
            "fingerprint_a"
        )


def test_reject_pruned_untracked_study():

    study = optuna.create_study()

    def objective(trial):

        trial.report(10.0, step=0)

        raise optuna.TrialPruned()

    study.optimize(objective, n_trials=1)

    with pytest.raises(RuntimeError):

        verify_study_data(
            study,
            "fingerprint_a"
        )


# --------------------------------------------------
# Prediction integrity tests
# --------------------------------------------------

def test_matching_predictions(
    predictions,
    expected_points
):

    verify_fold_predictions(
        predictions,
        expected_points
    )


def test_prediction_order_independence(
    predictions,
    expected_points
):

    shuffled = predictions.sample(
        frac=1,
        random_state=42
    )

    verify_fold_predictions(
        shuffled,
        expected_points
    )


def test_duplicate_prediction_rejected(
    predictions,
    expected_points
):

    duplicate = pd.concat(
        [predictions, predictions.iloc[[0]]],
        ignore_index=True
    )

    with pytest.raises(ValueError):

        verify_fold_predictions(
            duplicate,
            expected_points
        )


def test_missing_prediction_rejected(
    predictions,
    expected_points
):

    with pytest.raises(AssertionError):

        verify_fold_predictions(
            predictions.iloc[:-1],
            expected_points
        )


def test_incorrect_rul_rejected(
    predictions,
    expected_points
):

    predictions.loc[0, "Actual_RUL"] += 1

    with pytest.raises(AssertionError):

        verify_fold_predictions(
            predictions,
            expected_points
        )


def test_incorrect_engine_rejected(
    predictions,
    expected_points
):

    predictions.loc[0, "engine_id"] = 999

    with pytest.raises(AssertionError):

        verify_fold_predictions(
            predictions,
            expected_points
        )


def test_incorrect_cycle_rejected(
    predictions,
    expected_points
):

    predictions.loc[0, "cycle"] += 1

    with pytest.raises(AssertionError):

        verify_fold_predictions(
            predictions,
            expected_points
        )


# --------------------------------------------------
# Metric aggregation tests
# --------------------------------------------------

def test_aggregate_overall_metrics(
    predictions,
    fold_metrics
):

    results = aggregate_trial_metrics(
        predictions,
        fold_metrics
    )

    assert results["MAE"] == pytest.approx(5.5)

    assert results["RMSE"] == pytest.approx(
        np.sqrt(38.5)
    )

    assert results["Unique_Engines"] == 2

    assert results["Number_of_Predictions"] == 4


def test_aggregate_critical_metrics(
    predictions,
    fold_metrics
):

    results = aggregate_trial_metrics(
        predictions,
        fold_metrics,
        critical_threshold=25
    )

    assert results["Critical_Observations"] == 2

    assert results["Critical_RMSE"] == pytest.approx(
        np.sqrt(14.5)
    )

    assert results["Critical_MAE"] == pytest.approx(
        3.5
    )

    assert results["Critical_Bias"] == pytest.approx(
        1.5
    )

    assert results["Critical_Late_Rate"] == 50.0

    assert results[
        "Critical_Max_Overprediction"
    ] == 5.0

    assert results[
        "Critical_Overprediction_Above_10_Rate"
    ] == 0.0


def test_critical_large_overprediction(
    predictions,
    fold_metrics
):

    predictions.loc[1, "Predicted_RUL"] = 25.0

    results = aggregate_trial_metrics(
        predictions,
        fold_metrics
    )

    assert results[
        "Critical_Overprediction_Above_10_Rate"
    ] == 50.0

    assert results[
        "Critical_Max_Overprediction"
    ] == 15.0


def test_no_critical_observations(
    predictions,
    fold_metrics
):

    with pytest.raises(ValueError):

        aggregate_trial_metrics(
            predictions,
            fold_metrics,
            critical_threshold=1
        )


def test_engine_balanced_rmse(
    predictions,
    fold_metrics
):

    results = aggregate_trial_metrics(
        predictions,
        fold_metrics
    )

    assert results[
        "Engine_Balanced_RMSE"
    ] == pytest.approx(np.sqrt(38.5))


def test_fold_statistics(
    predictions,
    fold_metrics
):

    results = aggregate_trial_metrics(
        predictions,
        fold_metrics
    )

    assert results[
        "Fold_RMSE_Mean"
    ] == pytest.approx(
        fold_metrics["RMSE"].mean()
    )

    assert results[
        "Fold_RMSE_Std"
    ] == pytest.approx(
        fold_metrics["RMSE"].std(ddof=1)
    )

    assert results[
        "Mean_Number_of_Trees"
    ] == 125.0

    assert results[
        "Total_Training_Time_Seconds"
    ] == 3.0


def test_single_fold_standard_deviation(
    predictions,
    fold_metrics
):

    results = aggregate_trial_metrics(
        predictions,
        fold_metrics.iloc[[0]]
    )

    assert results["Fold_RMSE_Std"] == 0.0


# --------------------------------------------------
# JSON serialization tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "value,expected",
    [
        (np.int64(5), 5),
        (np.float64(2.5), 2.5),
        (np.bool_(True), True),
        (float("nan"), None),
        (float("inf"), None),
        (float("-inf"), None),
        ("F5", "F5"),
        (None, None)
    ]
)
def test_json_safe_scalar(value, expected):

    assert json_safe(value) == expected


def test_json_safe_nested_structure():

    payload = {
        "values": [
            np.int64(5),
            np.float64(2.5),
            float("nan")
        ],
        "tuple": (1, 2)
    }

    result = json_safe(payload)

    assert result == {
        "values": [5, 2.5, None],
        "tuple": [1, 2]
    }

    json.dumps(result, allow_nan=False)


# --------------------------------------------------
# Cache tests
# --------------------------------------------------

@pytest.fixture
def lightweight_cache(
    config,
    expected_points
):

    # Construct a lightweight cache without loading
    # the actual NASA dataset.

    cache = FoldDataCache.__new__(
        FoldDataCache
    )

    cache.config = config

    cache.development = expected_points[
        ["engine_id", "cycle"]
    ].copy()

    cache.expected_points = expected_points.copy()

    cache.cv_config = {}

    cache.folds = [
        {
            "fold_id": 1,
            "eval_engines": [1]
        },
        {
            "fold_id": 2,
            "eval_engines": [2]
        }
    ]

    cache.cache = {}

    cache.cache_enabled = True

    return cache


def test_valid_evaluation_points(
    lightweight_cache
):

    lightweight_cache.validate_evaluation_points()


def test_missing_evaluation_column(
    lightweight_cache
):

    lightweight_cache.expected_points.drop(
        columns=["RUL"],
        inplace=True
    )

    with pytest.raises(ValueError):

        lightweight_cache.validate_evaluation_points()


def test_empty_evaluation_points(
    lightweight_cache
):

    lightweight_cache.expected_points = (
        lightweight_cache.expected_points.iloc[:0]
    )

    with pytest.raises(ValueError):

        lightweight_cache.validate_evaluation_points()


def test_duplicate_evaluation_points(
    lightweight_cache
):

    points = lightweight_cache.expected_points

    lightweight_cache.expected_points = pd.concat(
        [points, points.iloc[[0]]]
    )

    with pytest.raises(ValueError):

        lightweight_cache.validate_evaluation_points()


def test_evaluation_engine_mismatch(
    lightweight_cache
):

    lightweight_cache.expected_points.loc[
        0, "engine_id"
    ] = 999

    with pytest.raises(ValueError):

        lightweight_cache.validate_evaluation_points()


def test_evaluation_fold_mismatch(
    lightweight_cache
):

    lightweight_cache.expected_points.loc[
        0, "fold_id"
    ] = 999

    with pytest.raises(ValueError):

        lightweight_cache.validate_evaluation_points()


def test_evaluation_fold_engine_mismatch(
    lightweight_cache
):

    lightweight_cache.expected_points.loc[
        0, "fold_id"
    ] = 2

    with pytest.raises(ValueError):

        lightweight_cache.validate_evaluation_points()


def test_unsupported_cache_feature(
    lightweight_cache
):

    with pytest.raises(ValueError):

        lightweight_cache.get(
            "Unknown",
            lightweight_cache.folds[0]
        )


@pytest.fixture
def mock_feature_preparation(
    monkeypatch,
    expected_points
):

    def prepare(
        development,
        fold,
        cv_config,
        feature_name
    ):

        data = expected_points[
            expected_points["fold_id"]
            == fold["fold_id"]
        ].copy()

        return {
            "inner_train": data.copy(),
            "inner_stop": data.copy(),
            "outer_train": data.copy(),
            "outer_eval": data.copy(),
            "inner_features": ["sensor_2"],
            "outer_features": ["sensor_2"]
        }

    mocked = Mock(side_effect=prepare)

    monkeypatch.setattr(
        objective_module,
        "prepare_feature_fold",
        mocked
    )

    return mocked


def test_cache_reuse(
    lightweight_cache,
    mock_feature_preparation
):

    fold = lightweight_cache.folds[0]

    first = lightweight_cache.get("F5", fold)

    second = lightweight_cache.get("F5", fold)

    assert first is second

    assert mock_feature_preparation.call_count == 1


def test_cache_feature_isolation(
    lightweight_cache,
    mock_feature_preparation
):

    fold = lightweight_cache.folds[0]

    first = lightweight_cache.get("F5", fold)

    second = lightweight_cache.get("F7", fold)

    assert first is not second

    assert len(lightweight_cache.cache) == 2


def test_cache_fold_isolation(
    lightweight_cache,
    mock_feature_preparation
):

    for fold in lightweight_cache.folds:

        lightweight_cache.get("F5", fold)

    assert len(lightweight_cache.cache) == 2

    assert mock_feature_preparation.call_count == 2


def test_disabled_cache(
    lightweight_cache,
    mock_feature_preparation
):

    lightweight_cache.cache_enabled = False

    fold = lightweight_cache.folds[0]

    lightweight_cache.get("F5", fold)

    lightweight_cache.get("F5", fold)

    assert not lightweight_cache.cache

    assert mock_feature_preparation.call_count == 2


def test_cache_memory_and_cleanup(
    lightweight_cache,
    mock_feature_preparation
):

    assert lightweight_cache.memory_usage_mb() == 0

    lightweight_cache.get(
        "F5",
        lightweight_cache.folds[0]
    )

    assert lightweight_cache.memory_usage_mb() > 0

    lightweight_cache.clear()

    assert not lightweight_cache.cache

    assert lightweight_cache.memory_usage_mb() == 0


# --------------------------------------------------
# Artifact generation tests
# --------------------------------------------------

def test_save_trial_artifacts(
    config,
    predictions,
    fold_metrics
):

    trial = SimpleNamespace(number=3)

    directory = save_trial_artifacts(
        config,
        trial,
        {"feature_config": "F5"},
        predictions,
        fold_metrics,
        state="EVALUATED",
        metrics={"RMSE": np.float64(6.2)}
    )

    assert directory.name == "trial_00003"

    assert (directory / "predictions.csv").exists()

    assert (directory / "fold_metrics.csv").exists()

    assert (
        directory / "trial_metadata.json"
    ).exists()

    metadata = json.loads(
        (directory / "trial_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert metadata["trial_number"] == 3

    assert metadata["state"] == "EVALUATED"

    assert metadata["completed_folds"] == 2

    assert metadata["prediction_count"] == 4

    assert metadata["metrics"]["RMSE"] == 6.2

    assert not (
        directory / "trial_metadata.tmp"
    ).exists()


def test_disable_optional_trial_exports(
    config,
    predictions,
    fold_metrics
):

    config["artifacts"][
        "save_trial_predictions"
    ] = False

    config["artifacts"][
        "save_trial_metrics"
    ] = False

    directory = save_trial_artifacts(
        config,
        SimpleNamespace(number=0),
        {},
        predictions,
        fold_metrics,
        state="EVALUATED"
    )

    assert not (
        directory / "predictions.csv"
    ).exists()

    assert not (
        directory / "fold_metrics.csv"
    ).exists()

    assert (
        directory / "trial_metadata.json"
    ).exists()


# --------------------------------------------------
# Complete objective execution
# --------------------------------------------------

def test_complete_objective(
    config,
    fake_cache,
    mock_training,
    reference_parameters
):

    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.NopPruner()
    )

    study.enqueue_trial(reference_parameters)

    objective = XGBoostOptimizationObjective(
        config,
        fake_cache
    )

    study.optimize(objective, n_trials=1)

    trial = study.best_trial

    assert trial.state == (
        optuna.trial.TrialState.COMPLETE
    )

    assert trial.value == pytest.approx(
        np.sqrt(38.5)
    )

    assert trial.user_attrs[
        "completed_folds"
    ] == 2

    assert trial.user_attrs[
        "Number_of_Predictions"
    ] == 4

    assert mock_training.call_count == 2

    assert fake_cache.get.call_count == 2

    assert len(trial.intermediate_values) == 2


def test_reference_training_budget(
    config,
    fake_cache,
    mock_training,
    reference_parameters
):

    study = optuna.create_study()

    study.enqueue_trial(
        reference_parameters,
        user_attrs={
            "trial_purpose": "reference_configuration"
        }
    )

    objective = XGBoostOptimizationObjective(
        config,
        fake_cache
    )

    study.optimize(objective, n_trials=1)

    parameters = study.best_trial.user_attrs[
        "effective_model_parameters"
    ]

    assert parameters["n_estimators"] == 2000


def test_standard_training_budget(
    config,
    fake_cache,
    mock_training,
    reference_parameters
):

    study = optuna.create_study()

    study.enqueue_trial(reference_parameters)

    objective = XGBoostOptimizationObjective(
        config,
        fake_cache
    )

    study.optimize(objective, n_trials=1)

    parameters = study.best_trial.user_attrs[
        "effective_model_parameters"
    ]

    assert parameters["n_estimators"] == 3000


def test_uncapped_objective(
    config,
    fake_cache,
    mock_training,
    reference_parameters
):

    reference_parameters["rul_cap"] = "uncapped"

    study = optuna.create_study()

    study.enqueue_trial(reference_parameters)

    objective = XGBoostOptimizationObjective(
        config,
        fake_cache
    )

    study.optimize(objective, n_trials=1)

    assert study.best_trial.user_attrs[
        "effective_rul_cap"
    ] is None

    assert mock_training.call_args.args[1] is None


# --------------------------------------------------
# Pruning tests
# --------------------------------------------------

class AlwaysPrune(optuna.pruners.BasePruner):

    def prune(self, study, trial):

        return True


def test_objective_pruning(
    config,
    fake_cache,
    mock_training,
    reference_parameters
):

    study = optuna.create_study(
        pruner=AlwaysPrune()
    )

    study.enqueue_trial(reference_parameters)

    objective = XGBoostOptimizationObjective(
        config,
        fake_cache
    )

    study.optimize(objective, n_trials=1)

    trial = study.trials[0]

    assert trial.state == (
        optuna.trial.TrialState.PRUNED
    )

    assert trial.user_attrs[
        "completed_folds"
    ] == 1

    assert mock_training.call_count == 1


def test_reference_trial_not_pruned(
    config,
    fake_cache,
    mock_training,
    reference_parameters
):

    study = optuna.create_study(
        pruner=AlwaysPrune()
    )

    study.enqueue_trial(
        reference_parameters,
        user_attrs={
            "trial_purpose": "reference_configuration"
        }
    )

    objective = XGBoostOptimizationObjective(
        config,
        fake_cache
    )

    study.optimize(objective, n_trials=1)

    assert study.trials[0].state == (
        optuna.trial.TrialState.COMPLETE
    )

    assert mock_training.call_count == 2


def test_final_fold_not_pruned(
    config,
    fake_cache,
    mock_training,
    reference_parameters
):

    class FinalFoldPruner(
        optuna.pruners.BasePruner
    ):

        def prune(self, study, trial):

            return trial.last_step == 1

    study = optuna.create_study(
        pruner=FinalFoldPruner()
    )

    study.enqueue_trial(reference_parameters)

    objective = XGBoostOptimizationObjective(
        config,
        fake_cache
    )

    study.optimize(objective, n_trials=1)

    assert study.trials[0].state == (
        optuna.trial.TrialState.COMPLETE
    )


# --------------------------------------------------
# Invalid prediction tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "invalid_prediction",
    [
        float("nan"),
        float("inf"),
        -1.0,
        176.0
    ]
)
def test_objective_rejects_invalid_predictions(
    config,
    fake_cache,
    reference_parameters,
    predictions,
    monkeypatch,
    invalid_prediction
):

    def invalid_training(
        fold_data,
        rul_cap,
        params=None
    ):

        report = predictions[
            predictions["fold_id"]
            == fold_data["fold_id"]
        ].copy()

        report.loc[
            report.index[0],
            "Predicted_RUL"
        ] = invalid_prediction

        return {"RMSE": 10.0}, report

    monkeypatch.setattr(
        objective_module,
        "train_experiment_fold",
        invalid_training
    )

    study = optuna.create_study()

    study.enqueue_trial(reference_parameters)

    objective = XGBoostOptimizationObjective(
        config,
        fake_cache
    )

    with pytest.raises(ValueError):

        study.optimize(objective, n_trials=1)

    assert study.trials[0].state == (
        optuna.trial.TrialState.FAIL
    )
