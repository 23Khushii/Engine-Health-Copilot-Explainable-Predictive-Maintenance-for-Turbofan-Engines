
import copy
import json

import optuna
import pytest

from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
from optuna.trial import TrialState

from src.models.optuna_optimizer import (
    CONFIG_PATH,
    load_config,
    validate_config,
    resolve_project_path,
    create_config_fingerprint,
    create_storage,
    create_sampler,
    create_pruner,
    create_or_load_study,
    suggest_parameters,
    enqueue_reference_trial,
    get_study_summary,
    save_study_artifacts
)


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def config(tmp_path):

    settings = copy.deepcopy(
        load_config(CONFIG_PATH)
    )

    settings["study"]["name"] = "test_study"

    settings["study"]["storage_path"] = str(
        tmp_path / "optimization.db"
    )

    settings["artifacts"]["report_directory"] = str(
        tmp_path / "reports"
    )

    return settings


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


# --------------------------------------------------
# Configuration validation
# --------------------------------------------------

def test_valid_configuration(config):

    assert validate_config(config) == config


def test_load_default_configuration():

    config = load_config()

    assert config["experiment"]["subset"] == "FD001"

    assert config["experiment"]["n_folds"] == 5

    assert config["evaluation"]["primary_metric"] == "RMSE"


def test_missing_configuration_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_config(tmp_path / "missing.yaml")


@pytest.mark.parametrize(
    "invalid_config",
    [None, [], "invalid", 123]
)
def test_invalid_configuration_type(invalid_config):

    with pytest.raises(ValueError):

        validate_config(invalid_config)


@pytest.mark.parametrize(
    "section",
    [
        "experiment",
        "study",
        "sampler",
        "pruner",
        "trial_budget",
        "features",
        "target",
        "training",
        "search_space",
        "evaluation",
        "reference",
        "performance_targets",
        "artifacts"
    ]
)
def test_missing_configuration_section(
    config,
    section
):

    del config[section]

    with pytest.raises(ValueError):

        validate_config(config)


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("study", "direction", "maximize"),
        ("study", "n_jobs", 2),
        ("evaluation", "primary_metric", "MAE"),
        ("experiment", "n_folds", 1),
        ("training", "device", "cuda"),
        ("training", "n_jobs", 0),
        ("training", "n_estimators", 0),
        ("training", "early_stopping_rounds", 0),
        ("training", "early_stopping_rounds", 3000),
        ("features", "candidates", []),
        ("features", "candidates", ["F5", "F5"]),
        ("features", "candidates", ["Unknown"]),
        ("features", "reference", "F0"),
        ("target", "candidates", []),
        ("target", "candidates", [175, 175]),
        ("target", "reference", 999)
    ]
)
def test_invalid_configuration_values(
    config,
    section,
    key,
    value
):

    config[section][key] = value

    with pytest.raises(ValueError):

        validate_config(config)


@pytest.mark.parametrize(
    "cap",
    [
        0,
        -10,
        float("nan"),
        float("inf"),
        True,
        "invalid"
    ]
)
def test_invalid_target_cap(config, cap):

    config["target"]["candidates"] = [
        175,
        cap
    ]

    with pytest.raises(ValueError):

        validate_config(config)


@pytest.mark.parametrize(
    "budget",
    [0, -1, 1.5, True, "five"]
)
def test_invalid_trial_budget(config, budget):

    config["trial_budget"]["pilot"] = budget

    with pytest.raises(ValueError):

        validate_config(config)


@pytest.mark.parametrize(
    "specification",
    [
        {
            "type": "float",
            "low": 1,
            "high": 0
        },
        {
            "type": "float",
            "low": 0,
            "high": 1,
            "log": True
        },
        {
            "type": "float",
            "low": 0,
            "high": float("inf")
        },
        {
            "type": "int",
            "low": 1.5,
            "high": 5
        },
        {
            "type": "categorical",
            "choices": []
        },
        {
            "type": "categorical",
            "choices": [128, 128]
        },
        {
            "type": "unsupported"
        }
    ]
)
def test_invalid_search_space(
    config,
    specification
):

    config["search_space"]["learning_rate"] = (
        specification
    )

    with pytest.raises(ValueError):

        validate_config(config)


# --------------------------------------------------
# Project path resolution
# --------------------------------------------------

def test_absolute_path_resolution(tmp_path):

    assert resolve_project_path(
        tmp_path
    ) == tmp_path.resolve()


def test_relative_path_resolution():

    result = resolve_project_path(
        "configs/xgboost_optimization.yaml"
    )

    assert result == CONFIG_PATH.resolve()


# --------------------------------------------------
# Configuration fingerprint
# --------------------------------------------------

def test_fingerprint_deterministic(config):

    first = create_config_fingerprint(config)

    second = create_config_fingerprint(
        copy.deepcopy(config)
    )

    assert first == second

    assert len(first) == 64

    assert all(
        character in "0123456789abcdef"
        for character in first
    )


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("experiment", "random_state", 99),
        ("training", "n_estimators", 5000),
        ("training", "n_jobs", 4),
        ("sampler", "seed", 99),
        ("pruner", "n_startup_trials", 20),
        ("evaluation", "critical_rul_threshold", 30)
    ]
)
def test_fingerprint_detects_changes(
    config,
    section,
    key,
    value
):

    original = create_config_fingerprint(config)

    config[section][key] = value

    modified = create_config_fingerprint(config)

    assert original != modified


def test_trial_budget_does_not_change_fingerprint(
    config
):

    original = create_config_fingerprint(config)

    config["trial_budget"]["pilot"] = 10

    assert create_config_fingerprint(
        config
    ) == original


def test_reporting_settings_do_not_change_fingerprint(
    config
):

    original = create_config_fingerprint(config)

    config["artifacts"]["save_trial_predictions"] = False

    assert create_config_fingerprint(
        config
    ) == original


# --------------------------------------------------
# Sampler and pruner
# --------------------------------------------------

def test_create_sampler(config):

    sampler = create_sampler(config)

    assert isinstance(sampler, TPESampler)


def test_unsupported_sampler(config):

    config["sampler"]["name"] = "Unknown"

    with pytest.raises(ValueError):

        create_sampler(config)


def test_create_pruner(config):

    pruner = create_pruner(config)

    assert isinstance(pruner, MedianPruner)


def test_unsupported_pruner(config):

    config["pruner"]["name"] = "Unknown"

    with pytest.raises(ValueError):

        create_pruner(config)


# --------------------------------------------------
# Persistent storage
# --------------------------------------------------

def test_create_sqlite_storage(config):

    storage, database_path = create_storage(config)

    assert database_path.exists()

    assert database_path.suffix == ".db"

    assert isinstance(
        storage,
        optuna.storages.RDBStorage
    )


def test_create_new_study(config):

    study, database_path = create_or_load_study(
        config
    )

    assert database_path.exists()

    assert study.study_name == "test_study"

    assert len(study.trials) == 0

    assert study.direction.name == "MINIMIZE"

    assert study.user_attrs[
        "configuration_fingerprint"
    ] == create_config_fingerprint(config)


def test_restore_existing_study(config):

    first, _ = create_or_load_study(config)

    first.optimize(
        lambda trial: 12.5,
        n_trials=1
    )

    second, _ = create_or_load_study(config)

    assert len(second.trials) == 1

    assert second.best_value == pytest.approx(12.5)

    assert second.trials[0].state == (
        TrialState.COMPLETE
    )


def test_reject_incompatible_study_configuration(
    config
):

    create_or_load_study(config)

    config["training"]["n_estimators"] = 5000

    with pytest.raises(
        RuntimeError,
        match="configuration has changed"
    ):

        create_or_load_study(config)


def test_allow_trial_budget_change(config):

    create_or_load_study(config)

    config["trial_budget"]["pilot"] = 10

    study, _ = create_or_load_study(config)

    assert study.study_name == "test_study"


def test_reject_existing_untracked_trials(config):

    storage, _ = create_storage(config)

    study = optuna.create_study(
        study_name=config["study"]["name"],
        storage=storage,
        direction="minimize"
    )

    study.optimize(
        lambda trial: 10.0,
        n_trials=1
    )

    with pytest.raises(
        RuntimeError,
        match="no configuration fingerprint"
    ):

        create_or_load_study(config)


# --------------------------------------------------
# Hyperparameter suggestion
# --------------------------------------------------

def test_reference_parameter_suggestion(
    config,
    reference_parameters
):

    trial = optuna.trial.FixedTrial(
        reference_parameters
    )

    result = suggest_parameters(
        trial,
        config
    )

    assert result["feature_config"] == "F5"

    assert result["rul_cap"] == 175

    parameters = result["model_parameters"]

    assert parameters["learning_rate"] == 0.03

    assert parameters["max_depth"] == 6

    assert parameters["max_bin"] == 256

    assert parameters["n_estimators"] == 3000

    assert parameters["n_jobs"] == 8

    assert parameters["device"] == "cpu"

    assert parameters["random_state"] == 42


def test_uncapped_target(
    config,
    reference_parameters
):

    reference_parameters["rul_cap"] = "uncapped"

    trial = optuna.trial.FixedTrial(
        reference_parameters
    )

    result = suggest_parameters(
        trial,
        config
    )

    assert result["rul_cap"] is None


def test_secondary_feature_candidate(
    config,
    reference_parameters
):

    reference_parameters["feature_config"] = "F7"

    trial = optuna.trial.FixedTrial(
        reference_parameters
    )

    result = suggest_parameters(
        trial,
        config
    )

    assert result["feature_config"] == "F7"


def test_sampled_parameters_within_search_space(config):

    study = optuna.create_study(
        sampler=create_sampler(config)
    )

    trial = study.ask()

    result = suggest_parameters(
        trial,
        config
    )

    assert result["feature_config"] in (
        config["features"]["candidates"]
    )

    parameters = result["model_parameters"]

    for name, specification in (
        config["search_space"].items()
    ):

        value = parameters[name]

        if specification["type"] == "categorical":

            assert value in specification["choices"]

        else:

            assert (
                specification["low"]
                <= value
                <= specification["high"]
            )

    study.tell(trial, 10.0)


# --------------------------------------------------
# Reference trial management
# --------------------------------------------------

def test_enqueue_reference_trial(config):

    study, _ = create_or_load_study(config)

    enqueue_reference_trial(
        study,
        config
    )

    assert len(study.trials) == 1

    assert study.trials[0].state == TrialState.WAITING

    assert study.trials[0].user_attrs[
        "trial_purpose"
    ] == "reference_configuration"


def test_duplicate_reference_prevention(config):

    study, _ = create_or_load_study(config)

    enqueue_reference_trial(study, config)

    enqueue_reference_trial(study, config)

    assert len(study.trials) == 1


def test_reference_persists_after_reopening(config):

    study, _ = create_or_load_study(config)

    enqueue_reference_trial(study, config)

    restored, _ = create_or_load_study(config)

    enqueue_reference_trial(restored, config)

    assert len(restored.trials) == 1

    assert restored.trials[0].state == (
        TrialState.WAITING
    )


# --------------------------------------------------
# Study summary
# --------------------------------------------------

def test_empty_study_summary(config):

    study, _ = create_or_load_study(config)

    summary = get_study_summary(study)

    assert summary["total_trials"] == 0

    assert summary["completed_trials"] == 0

    assert summary["best_trial_number"] is None

    assert summary["best_objective_value"] is None


def test_waiting_trial_summary(config):

    study, _ = create_or_load_study(config)

    enqueue_reference_trial(study, config)

    summary = get_study_summary(study)

    assert summary["total_trials"] == 1

    assert summary["waiting_trials"] == 1

    assert summary["completed_trials"] == 0


def test_completed_trial_summary(config):

    study, _ = create_or_load_study(config)

    study.optimize(
        lambda trial: 15.0,
        n_trials=1
    )

    summary = get_study_summary(study)

    assert summary["completed_trials"] == 1

    assert summary["best_trial_number"] == 0

    assert summary["best_objective_value"] == 15.0


def test_pruned_trial_summary(config):

    study, _ = create_or_load_study(config)

    def objective(trial):

        trial.report(20.0, step=0)

        raise optuna.TrialPruned()

    study.optimize(
        objective,
        n_trials=1
    )

    summary = get_study_summary(study)

    assert summary["pruned_trials"] == 1

    assert summary["completed_trials"] == 0


def test_failed_trial_summary(config):

    study, _ = create_or_load_study(config)

    def objective(trial):

        raise ValueError("Intentional test failure")

    study.optimize(
        objective,
        n_trials=1,
        catch=(ValueError,)
    )

    summary = get_study_summary(study)

    assert summary["failed_trials"] == 1


def test_running_trial_summary(config):

    study, _ = create_or_load_study(config)

    trial = study.ask()

    summary = get_study_summary(study)

    assert summary["running_trials"] == 1

    study.tell(trial, 10.0)


# --------------------------------------------------
# Report generation
# --------------------------------------------------

def test_save_empty_study_artifacts(config):

    study, _ = create_or_load_study(config)

    report_dir = save_study_artifacts(
        study,
        config
    )

    assert (
        report_dir / "study_summary.json"
    ).exists()

    assert (
        report_dir / "trials.csv"
    ).exists()

    assert not (
        report_dir / "best_parameters.json"
    ).exists()


def test_save_completed_study_artifacts(config):

    study, _ = create_or_load_study(config)

    def objective(trial):

        value = trial.suggest_float(
            "test_parameter",
            1.0,
            5.0
        )

        trial.set_user_attr(
            "test_metric",
            123
        )

        return value

    study.optimize(
        objective,
        n_trials=2
    )

    report_dir = save_study_artifacts(
        study,
        config
    )

    best_path = (
        report_dir / "best_parameters.json"
    )

    assert best_path.exists()

    payload = json.loads(
        best_path.read_text(
            encoding="utf-8"
        )
    )

    assert payload["trial_number"] == (
        study.best_trial.number
    )

    assert payload["objective_value"] == (
        study.best_value
    )

    assert payload["parameters"] == (
        study.best_params
    )

    assert payload["user_attributes"][
        "test_metric"
    ] == 123


def test_disable_best_parameter_export(config):

    config["artifacts"][
        "save_best_parameters"
    ] = False

    study, _ = create_or_load_study(config)

    study.optimize(
        lambda trial: 10.0,
        n_trials=1
    )

    report_dir = save_study_artifacts(
        study,
        config
    )

    assert not (
        report_dir / "best_parameters.json"
    ).exists()
