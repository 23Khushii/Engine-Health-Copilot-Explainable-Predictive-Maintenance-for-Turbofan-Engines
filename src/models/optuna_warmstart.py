
import argparse
import json
import math
from pathlib import Path

import optuna

from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)

from optuna.trial import TrialState

from src.models.optuna_optimizer import (
    PROJECT_ROOT,
    load_config,
    create_or_load_study,
    resolve_project_path,
    save_study_artifacts,
)

from src.models.optuna_runner import (
    optimization_lock,
    get_completed_reference,
    verify_reference_performance,
)


SOURCE_CONFIG = (
    PROJECT_ROOT
    / "configs"
    / "xgboost_optimization.yaml"
)

TARGET_CONFIG = (
    PROJECT_ROOT
    / "configs"
    / "xgboost_refinement.yaml"
)


# --------------------------------------------------
# Study compatibility
# --------------------------------------------------

def verify_study_compatibility(
    source_study,
    target_study,
    source_config,
    target_config
):
    if source_study.study_name == target_study.study_name:
        raise ValueError(
            "Source and target studies must be different."
        )

    source_database = resolve_project_path(
        source_config["study"]["storage_path"]
    )

    target_database = resolve_project_path(
        target_config["study"]["storage_path"]
    )

    if source_database == target_database:
        raise ValueError(
            "Source and target databases must be different."
        )

    if source_study.direction != target_study.direction:
        raise RuntimeError("Study direction mismatch.")

    source_fingerprint = source_study.user_attrs.get(
        "data_fingerprint"
    )

    target_fingerprint = target_study.user_attrs.get(
        "data_fingerprint"
    )

    if not source_fingerprint or not target_fingerprint:
        raise RuntimeError(
            "Missing study data fingerprint."
        )

    if source_fingerprint != target_fingerprint:
        raise RuntimeError(
            "Study data fingerprints do not match."
        )

    for section in ["training", "evaluation"]:
        if source_config[section] != target_config[section]:
            raise RuntimeError(
                f"Incompatible {section} configuration."
            )

    for key in ["subset", "random_state", "n_folds"]:
        if (
            source_config["experiment"][key]
            != target_config["experiment"][key]
        ):
            raise RuntimeError(
                f"Experiment mismatch: {key}"
            )

    if get_completed_reference(target_study) is None:
        raise RuntimeError(
            "Target reference must complete before warm-start."
        )

    for study in [source_study, target_study]:
        running = study.get_trials(
            deepcopy=False,
            states=(TrialState.RUNNING,)
        )

        if running:
            raise RuntimeError(
                f"Study {study.study_name} has RUNNING trials."
            )

    return source_fingerprint


# --------------------------------------------------
# Target parameter distributions
# --------------------------------------------------

def build_target_distributions(config):
    distributions = {
        "feature_config": CategoricalDistribution(
            config["features"]["candidates"]
        ),
        "rul_cap": CategoricalDistribution(
            config["target"]["candidates"]
        ),
    }

    for name, spec in config["search_space"].items():

        parameter_type = spec["type"]

        if parameter_type == "float":

            distributions[name] = FloatDistribution(
                low=float(spec["low"]),
                high=float(spec["high"]),
                log=spec.get("log", False)
            )

        elif parameter_type == "int":

            distributions[name] = IntDistribution(
                low=int(spec["low"]),
                high=int(spec["high"]),
                log=spec.get("log", False)
            )

        elif parameter_type == "categorical":

            distributions[name] = CategoricalDistribution(
                spec["choices"]
            )

        else:

            raise ValueError(
                f"Unsupported distribution: {parameter_type}"
            )

    return distributions


# --------------------------------------------------
# Parameter compatibility
# --------------------------------------------------

def check_parameter_compatibility(
    parameters,
    distributions
):
    if set(parameters) != set(distributions):
        return False, "parameter_schema_mismatch"

    for name, distribution in distributions.items():

        value = parameters[name]

        if isinstance(
            distribution,
            CategoricalDistribution
        ):

            if value not in distribution.choices:
                return False, f"{name}_outside_search_space"

        elif isinstance(
            distribution,
            (FloatDistribution, IntDistribution)
        ):

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                return False, f"{name}_invalid_value"

            if not distribution.low <= value <= distribution.high:
                return False, f"{name}_outside_search_space"

            if isinstance(distribution, IntDistribution):
                if int(value) != value:
                    return False, f"{name}_not_integer"

    return True, "compatible"


def parameter_signature(parameters):
    return json.dumps(
        parameters,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False
    )


# --------------------------------------------------
# Historical metric validation
# --------------------------------------------------

def validate_historical_trial(trial, expected_folds):
    if trial.state != TrialState.COMPLETE:
        return False, "not_completed"

    if trial.value is None or not math.isfinite(trial.value):
        return False, "invalid_objective"

    required_metrics = [
        "RMSE",
        "MAE",
        "Mean_NASA_Score",
        "Critical_RMSE",
    ]

    for metric in required_metrics:

        value = trial.user_attrs.get(metric)

        if (
            value is None
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            return False, f"invalid_{metric}"

    if not math.isclose(
        trial.value,
        trial.user_attrs["RMSE"],
        rel_tol=1e-9,
        abs_tol=1e-9
    ):
        return False, "objective_metric_mismatch"

    if trial.user_attrs.get("completed_folds") != expected_folds:
        return False, "incomplete_folds"

    if set(trial.intermediate_values) != set(
        range(expected_folds)
    ):
        return False, "incomplete_intermediate_values"

    if not all(
        math.isfinite(value)
        for value in trial.intermediate_values.values()
    ):
        return False, "invalid_intermediate_values"

    if trial.user_attrs.get("Unique_Engines") != 80:
        return False, "unexpected_engine_count"

    if trial.user_attrs.get("Number_of_Predictions") != 400:
        return False, "unexpected_prediction_count"

    return True, "valid"


# --------------------------------------------------
# Prepare import candidates
# --------------------------------------------------

def prepare_historical_trials(
    source_study,
    target_study,
    target_config
):
    distributions = build_target_distributions(
        target_config
    )

    existing_signatures = {
        parameter_signature(trial.params)
        for trial in target_study.get_trials(
            deepcopy=False,
            states=(TrialState.COMPLETE,)
        )
    }

    candidates = []
    skipped = []

    source_trials = source_study.get_trials(
        deepcopy=False
    )

    for trial in source_trials:

        reason = None

        if trial.user_attrs.get(
            "trial_purpose"
        ) == "reference_configuration":

            reason = "reference_already_reproduced"

        else:

            valid, validation_reason = (
                validate_historical_trial(
                    trial,
                    target_config["experiment"]["n_folds"]
                )
            )

            if not valid:
                reason = validation_reason

        if reason is None:

            compatible, compatibility_reason = (
                check_parameter_compatibility(
                    trial.params,
                    distributions
                )
            )

            if not compatible:
                reason = compatibility_reason

        if reason is None:

            signature = parameter_signature(
                trial.params
            )

            if signature in existing_signatures:
                reason = "duplicate_configuration"

        if reason is not None:

            skipped.append({
                "source_trial": trial.number,
                "reason": reason
            })

            continue

        attributes = dict(trial.user_attrs)

        attributes.update({
            "trial_purpose": "historical_warmstart",
            "imported_historical_trial": True,
            "source_study": source_study.study_name,
            "source_trial_number": trial.number,
            "source_objective_value": trial.value,
            "source_data_fingerprint":
                source_study.user_attrs["data_fingerprint"],
        })

        imported_trial = optuna.trial.create_trial(
            state=TrialState.COMPLETE,
            value=trial.value,
            params=dict(trial.params),
            distributions=distributions,
            user_attrs=attributes,
            intermediate_values=dict(
                trial.intermediate_values
            )
        )

        candidates.append({
            "source_trial": trial.number,
            "rmse": trial.value,
            "trial": imported_trial,
        })

        existing_signatures.add(signature)

    return candidates, skipped


# --------------------------------------------------
# Warm-start execution
# --------------------------------------------------

def run_warmstart(
    source_config_path=SOURCE_CONFIG,
    target_config_path=TARGET_CONFIG,
    apply=False
):
    source_config = load_config(source_config_path)
    target_config = load_config(target_config_path)

    source_report_dir = resolve_project_path(
        source_config["artifacts"]["report_directory"]
    )

    target_report_dir = resolve_project_path(
        target_config["artifacts"]["report_directory"]
    )

    if source_report_dir == target_report_dir:
        raise ValueError(
            "Source and target report directories must differ."
        )

    with optimization_lock(source_report_dir):
        with optimization_lock(target_report_dir):

            source_study, _ = create_or_load_study(
                source_config
            )

            target_study, _ = create_or_load_study(
                target_config
            )

            fingerprint = verify_study_compatibility(
                source_study,
                target_study,
                source_config,
                target_config
            )

            verify_reference_performance(
                target_study,
                target_config,
                target_report_dir
            )

            candidates, skipped = (
                prepare_historical_trials(
                    source_study,
                    target_study,
                    target_config
                )
            )

            print("\n--- Historical Warm-Start ---")

            print(f"Source study: {source_study.study_name}")
            print(f"Target study: {target_study.study_name}")
            print(f"Data fingerprint: {fingerprint}")
            print(f"Source trials: {len(source_study.trials)}")
            print(f"Target trials before: {len(target_study.trials)}")
            print(f"Compatible unique trials: {len(candidates)}")
            print(f"Skipped trials: {len(skipped)}")

            print("\n--- Import Candidates ---")

            for candidate in candidates:

                print(
                    f"Source trial {candidate['source_trial']} | "
                    f"RMSE: {candidate['rmse']:.6f}"
                )

            print("\n--- Skipped Trials ---")

            for item in skipped:

                print(
                    f"Source trial {item['source_trial']} | "
                    f"{item['reason']}"
                )

            imported = []

            if apply:

                for candidate in candidates:

                    target_study.add_trial(
                        candidate["trial"]
                    )

                    imported.append({
                        "source_trial": candidate["source_trial"],
                        "target_trial": target_study.trials[-1].number,
                        "rmse": candidate["rmse"],
                    })

                save_study_artifacts(
                    target_study,
                    target_config
                )

            report = {
                "mode": "apply" if apply else "dry_run",
                "source_study": source_study.study_name,
                "target_study": target_study.study_name,
                "data_fingerprint": fingerprint,
                "candidate_count": len(candidates),
                "skipped_count": len(skipped),
                "imported_count": len(imported),
                "candidates": [
                    {
                        "source_trial": item["source_trial"],
                        "rmse": item["rmse"]
                    }
                    for item in candidates
                ],
                "skipped": skipped,
                "imported": imported,
                "target_total_trials": len(
                    target_study.trials
                ),
            }

            filename = (
                "warmstart_import.json"
                if apply
                else "warmstart_preview.json"
            )

            report_path = target_report_dir / filename

            report_path.write_text(
                json.dumps(
                    report,
                    indent=4,
                    allow_nan=False
                ),
                encoding="utf-8"
            )

            print("\n--- Warm-Start Summary ---")

            print(f"Imported trials: {len(imported)}")
            print(f"Target total trials: {len(target_study.trials)}")
            print(f"Report: {report_path}")

            if apply:
                print("Historical warm-start completed.")
            else:
                print("Dry run completed. No trials imported.")

            return report


# --------------------------------------------------
# Command-line interface
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Historical Optuna trial warm-start"
    )

    parser.add_argument(
        "--source-config",
        type=Path,
        default=SOURCE_CONFIG
    )

    parser.add_argument(
        "--target-config",
        type=Path,
        default=TARGET_CONFIG
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Import compatible historical trials."
    )

    args = parser.parse_args()

    run_warmstart(
        source_config_path=args.source_config,
        target_config_path=args.target_config,
        apply=args.apply
    )


if __name__ == "__main__":
    main()
