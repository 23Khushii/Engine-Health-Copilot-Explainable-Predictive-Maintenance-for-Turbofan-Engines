
import argparse
import hashlib
import json
import math
from pathlib import Path

import optuna
import yaml

from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner
from optuna.storages import RDBStorage
from optuna.trial import TrialState

from src.preprocessing.advanced_features import (
    FEATURE_CONFIGS
)

from src.models.xgboost_model import (
    DEFAULT_PARAMS
)


# --------------------------------------------------
# Project configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "xgboost_optimization.yaml"
)

INFRASTRUCTURE_VERSION = 1


# --------------------------------------------------
# Configuration validation
# --------------------------------------------------

def validate_config(config):

    required_sections = {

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
    }

    if not isinstance(config, dict):

        raise ValueError(
            "Configuration must be a dictionary"
        )

    missing = required_sections.difference(config)

    if missing:

        raise ValueError(
            f"Missing configuration sections: "
            f"{sorted(missing)}"
        )

    if config["study"]["direction"] != "minimize":

        raise ValueError(
            "RMSE optimization must minimize"
        )

    if config["evaluation"]["primary_metric"] != "RMSE":

        raise ValueError(
            "Unsupported primary metric"
        )

    if config["study"]["n_jobs"] != 1:

        raise ValueError(
            "Only sequential Optuna trials "
            "are currently supported"
        )

    if config["experiment"]["n_folds"] < 2:

        raise ValueError(
            "At least two folds are required"
        )

    if config["training"]["device"] != "cpu":

        raise ValueError(
            "This configuration requires CPU training"
        )

    if config["training"]["n_jobs"] < 1:

        raise ValueError(
            "Invalid training thread count"
        )

    if config["training"]["n_estimators"] < 1:

        raise ValueError(
            "Invalid estimator count"
        )

    if not (
        0
        < config["training"]["early_stopping_rounds"]
        < config["training"]["n_estimators"]
    ):

        raise ValueError(
            "Invalid early stopping configuration"
        )

    feature_candidates = config["features"]["candidates"]

    if not feature_candidates:

        raise ValueError(
            "No feature candidates"
        )

    if len(feature_candidates) != len(
        set(feature_candidates)
    ):

        raise ValueError(
            "Duplicate feature candidates"
        )

    for name in feature_candidates:

        if name not in FEATURE_CONFIGS:

            raise ValueError(
                f"Unknown feature configuration: {name}"
            )

    if config["features"]["reference"] not in (
        feature_candidates
    ):

        raise ValueError(
            "Reference feature configuration "
            "is not a candidate"
        )

    target_candidates = config["target"]["candidates"]

    if not target_candidates:

        raise ValueError(
            "No RUL target candidates"
        )

    if len(target_candidates) != len(
        set(target_candidates)
    ):

        raise ValueError(
            "Duplicate target candidates"
        )

    for cap in target_candidates:

        if cap == "uncapped":

            continue

        if (
            isinstance(cap, bool)
            or not isinstance(cap, (int, float))
            or not math.isfinite(cap)
            or cap <= 0
        ):

            raise ValueError(
                f"Invalid RUL cap: {cap}"
            )

    if config["target"]["reference"] not in (
        target_candidates
    ):

        raise ValueError(
            "Reference RUL cap is not a candidate"
        )

    for stage, budget in config["trial_budget"].items():

        if (
            not isinstance(budget, int)
            or isinstance(budget, bool)
            or budget < 1
        ):

            raise ValueError(
                f"Invalid trial budget: {stage}"
            )

    for name, specification in (
        config["search_space"].items()
    ):

        parameter_type = specification["type"]

        if parameter_type in ("float", "int"):

            low = specification["low"]

            high = specification["high"]

            if (
                not math.isfinite(low)
                or not math.isfinite(high)
                or low >= high
            ):

                raise ValueError(
                    f"Invalid parameter range: {name}"
                )

            if (
                specification.get("log", False)
                and low <= 0
            ):

                raise ValueError(
                    f"Invalid logarithmic range: {name}"
                )

            if parameter_type == "int":

                if not (
                    isinstance(low, int)
                    and isinstance(high, int)
                ):

                    raise ValueError(
                        f"Integer bounds required: {name}"
                    )

        elif parameter_type == "categorical":

            choices = specification["choices"]

            if not choices:

                raise ValueError(
                    f"No categorical choices: {name}"
                )

            if len(choices) != len(set(choices)):

                raise ValueError(
                    f"Duplicate categorical choices: {name}"
                )

        else:

            raise ValueError(
                f"Unsupported parameter type: "
                f"{parameter_type}"
            )

    return config


# --------------------------------------------------
# Load YAML configuration
# --------------------------------------------------

def load_config(path=CONFIG_PATH):

    path = Path(path)

    if not path.exists():

        raise FileNotFoundError(
            f"Configuration not found: {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        config = yaml.safe_load(file)

    return validate_config(config)


# --------------------------------------------------
# Resolve project paths
# --------------------------------------------------

def resolve_project_path(path):

    path = Path(path)

    if path.is_absolute():

        return path.resolve()

    return (PROJECT_ROOT / path).resolve()


# --------------------------------------------------
# Configuration fingerprint
# --------------------------------------------------

def create_config_fingerprint(config):

    # Trial budgets and reporting settings may change
    # without changing the optimization objective.

    relevant_sections = [

        "experiment",
        "study",
        "sampler",
        "pruner",
        "features",
        "target",
        "training",
        "search_space",
        "evaluation"
    ]

    payload = {

        section: config[section]

        for section in relevant_sections
    }

    payload["infrastructure_version"] = (
        INFRASTRUCTURE_VERSION
    )

    payload["optuna_version"] = optuna.__version__

    payload["feature_definitions"] = {

        name: FEATURE_CONFIGS[name].to_dict()

        for name in config["features"]["candidates"]
    }

    payload["default_xgboost_parameters"] = (
        DEFAULT_PARAMS
    )

    serialized = json.dumps(

        payload,

        sort_keys=True,

        separators=(",", ":"),

        allow_nan=False
    )

    return hashlib.sha256(

        serialized.encode("utf-8")

    ).hexdigest()


# --------------------------------------------------
# Persistent SQLite storage
# --------------------------------------------------

def create_storage(config):

    database_path = resolve_project_path(
        config["study"]["storage_path"]
    )

    database_path.parent.mkdir(

        parents=True,

        exist_ok=True
    )

    storage_url = (
        f"sqlite:///{database_path.as_posix()}"
    )

    storage = RDBStorage(

        url=storage_url,

        engine_kwargs={

            "connect_args": {

                "timeout": 60
            }
        }
    )

    return storage, database_path


# --------------------------------------------------
# TPE sampler
# --------------------------------------------------

def create_sampler(config):

    settings = config["sampler"]

    if settings["name"] != "TPE":

        raise ValueError(
            "Unsupported sampler"
        )

    return TPESampler(

        seed=settings["seed"],

        n_startup_trials=(
            settings["n_startup_trials"]
        ),

        multivariate=settings["multivariate"]
    )


# --------------------------------------------------
# Median pruner
# --------------------------------------------------

def create_pruner(config):

    settings = config["pruner"]

    if settings["name"] != "MedianPruner":

        raise ValueError(
            "Unsupported pruner"
        )

    return MedianPruner(

        n_startup_trials=(
            settings["n_startup_trials"]
        ),

        n_warmup_steps=(
            settings["n_warmup_steps"]
        ),

        interval_steps=(
            settings["interval_steps"]
        )
    )


# --------------------------------------------------
# Create or restore study
# --------------------------------------------------

def create_or_load_study(config):

    storage, database_path = create_storage(
        config
    )

    sampler = create_sampler(config)

    pruner = create_pruner(config)

    study = optuna.create_study(

        study_name=config["study"]["name"],

        storage=storage,

        direction=config["study"]["direction"],

        sampler=sampler,

        pruner=pruner,

        load_if_exists=(
            config["study"]["load_if_exists"]
        )
    )

    fingerprint = create_config_fingerprint(
        config
    )

    saved_fingerprint = study.user_attrs.get(
        "configuration_fingerprint"
    )

    if saved_fingerprint is None:

        if study.trials:

            raise RuntimeError(
                "Existing trials have no configuration "
                "fingerprint. Use a new study name."
            )

        study.set_user_attr(

            "configuration_fingerprint",

            fingerprint
        )

        study.set_user_attr(

            "infrastructure_version",

            INFRASTRUCTURE_VERSION
        )

        study.set_user_attr(

            "subset",

            config["experiment"]["subset"]
        )

        study.set_user_attr(

            "primary_metric",

            config["evaluation"]["primary_metric"]
        )

        study.set_user_attr(

            "random_state",

            config["experiment"]["random_state"]
        )

    elif saved_fingerprint != fingerprint:

        raise RuntimeError(

            "Optimization configuration has changed. "

            "Use a new study name to prevent mixing "

            "incompatible trials."
        )

    return study, database_path


# --------------------------------------------------
# Suggest trial hyperparameters
# --------------------------------------------------

def suggest_parameters(trial, config):

    feature_name = trial.suggest_categorical(

        "feature_config",

        config["features"]["candidates"]
    )

    target = trial.suggest_categorical(

        "rul_cap",

        config["target"]["candidates"]
    )

    rul_cap = (

        None

        if target == "uncapped"

        else target
    )

    parameters = DEFAULT_PARAMS.copy()

    parameters.update(
        config["training"]
    )

    parameters["random_state"] = (
        config["experiment"]["random_state"]
    )

    for name, specification in (
        config["search_space"].items()
    ):

        parameter_type = specification["type"]

        if parameter_type == "float":

            value = trial.suggest_float(

                name,

                specification["low"],

                specification["high"],

                log=specification.get(
                    "log",
                    False
                )
            )

        elif parameter_type == "int":

            value = trial.suggest_int(

                name,

                specification["low"],

                specification["high"],

                log=specification.get(
                    "log",
                    False
                )
            )

        elif parameter_type == "categorical":

            value = trial.suggest_categorical(

                name,

                specification["choices"]
            )

        else:

            raise ValueError(
                f"Unsupported parameter: {name}"
            )

        parameters[name] = value

    return {

        "feature_config": feature_name,

        "rul_cap": rul_cap,

        "model_parameters": parameters
    }


# --------------------------------------------------
# Queue the original reference configuration
# --------------------------------------------------

def enqueue_reference_trial(study, config):

    reference = {

        "feature_config": (
            config["features"]["reference"]
        ),

        "rul_cap": (
            config["target"]["reference"]
        ),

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

    # Validate the reference against the search space
    # before adding it to persistent storage.

    fixed_trial = optuna.trial.FixedTrial(
        reference
    )

    suggest_parameters(
        fixed_trial,
        config
    )

    for name, specification in (
        config["search_space"].items()
    ):

        value = reference[name]

        if specification["type"] == "categorical":

            if value not in specification["choices"]:

                raise ValueError(
                    f"Reference outside search space: {name}"
                )

        elif not (
            specification["low"]
            <= value
            <= specification["high"]
        ):

            raise ValueError(
                f"Reference outside search space: {name}"
            )

    study.enqueue_trial(

        reference,

        user_attrs={

            "trial_purpose": "reference_configuration"
        },

        skip_if_exists=True
    )


# --------------------------------------------------
# Study status
# --------------------------------------------------

def get_study_summary(study):

    trials = study.get_trials(
        deepcopy=False
    )

    counts = {

        state.name: sum(

            trial.state == state

            for trial in trials
        )

        for state in TrialState
    }

    summary = {

        "study_name": study.study_name,

        "total_trials": len(trials),

        "completed_trials": counts["COMPLETE"],

        "pruned_trials": counts["PRUNED"],

        "failed_trials": counts["FAIL"],

        "running_trials": counts["RUNNING"],

        "waiting_trials": counts["WAITING"],

        "best_trial_number": None,

        "best_objective_value": None
    }

    if counts["COMPLETE"] > 0:

        summary["best_trial_number"] = (
            study.best_trial.number
        )

        summary["best_objective_value"] = float(
            study.best_value
        )

    return summary


def print_study_summary(study):

    summary = get_study_summary(
        study
    )

    print("\n--- Optuna Study Status ---")

    for key, value in summary.items():

        label = key.replace(
            "_",
            " "
        ).title()

        print(f"{label}: {value}")


# --------------------------------------------------
# Save study artifacts
# --------------------------------------------------

def save_study_artifacts(study, config):

    report_dir = resolve_project_path(

        config["artifacts"]["report_directory"]
    )

    report_dir.mkdir(

        parents=True,

        exist_ok=True
    )

    summary = get_study_summary(study)

    with open(

        report_dir / "study_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            summary,

            file,

            indent=4
        )

    trials_df = study.trials_dataframe()

    trials_df.to_csv(

        report_dir / "trials.csv",

        index=False
    )

    if (
        summary["completed_trials"] > 0

        and config["artifacts"]["save_best_parameters"]
    ):

        best = study.best_trial

        payload = {

            "trial_number": best.number,

            "objective_value": float(best.value),

            "parameters": best.params,

            "user_attributes": best.user_attrs
        }

        with open(

            report_dir / "best_parameters.json",

            "w",

            encoding="utf-8"

        ) as file:

            json.dump(

                payload,

                file,

                indent=4
            )

    return report_dir


# --------------------------------------------------
# Infrastructure initialization
# --------------------------------------------------

def initialize_optimization(config_path=CONFIG_PATH):

    config = load_config(
        config_path
    )

    study, database_path = create_or_load_study(
        config
    )

    enqueue_reference_trial(
        study,
        config
    )

    report_dir = save_study_artifacts(

        study,

        config
    )

    print(
        "\n--- Optimization Infrastructure ---"
    )

    print(
        f"Dataset: {config['experiment']['subset']}"
    )

    print(
        f"Sampler: {config['sampler']['name']}"
    )

    print(
        f"Pruner: {config['pruner']['name']}"
    )

    print(
        f"Training threads: "
        f"{config['training']['n_jobs']}"
    )

    print(
        f"Database: {database_path}"
    )

    print(
        f"Reports: {report_dir}"
    )

    print(

        "Configuration fingerprint: "

        + study.user_attrs[
            "configuration_fingerprint"
        ]
    )

    print_study_summary(
        study
    )

    print(
        "\nOptimization infrastructure "
        "initialized successfully!"
    )

    return study


# --------------------------------------------------
# Command-line interface
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(

        description=(
            "Persistent XGBoost RUL optimization"
        )
    )

    parser.add_argument(

        "--config",

        type=Path,

        default=CONFIG_PATH
    )

    parser.add_argument(

        "--status",

        action="store_true",

        help="Display existing study status"
    )

    args = parser.parse_args()

    if args.status:

        config = load_config(
            args.config
        )

        database_path = resolve_project_path(

            config["study"]["storage_path"]
        )

        if not database_path.exists():

            raise FileNotFoundError(
                "Study database does not exist"
            )

        storage, _ = create_storage(config)

        study = optuna.load_study(

            study_name=config["study"]["name"],

            storage=storage
        )

        print_study_summary(study)

    else:

        initialize_optimization(
            args.config
        )


if __name__ == "__main__":

    main()
