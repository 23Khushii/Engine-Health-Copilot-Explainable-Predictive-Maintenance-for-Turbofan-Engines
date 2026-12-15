
import argparse
import gc
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import optuna

from optuna.trial import TrialState
from optuna.samplers import TPESampler

from src.models.optuna_optimizer import (
    CONFIG_PATH,
    load_config,
    resolve_project_path,
    create_or_load_study,
    enqueue_reference_trial,
    get_study_summary,
    save_study_artifacts
)

from src.models.optuna_objective import (
    FoldDataCache,
    XGBoostOptimizationObjective,
    verify_study_data,
    json_safe
)


# --------------------------------------------------
# Prevent concurrent optimization processes
# --------------------------------------------------

@contextmanager
def optimization_lock(report_dir):

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    lock_path = report_dir / "optimization.lock"

    try:

        descriptor = os.open(
            lock_path,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY
        )

    except FileExistsError:

        raise RuntimeError(
            f"Optimization lock already exists: "
            f"{lock_path}. Verify that no optimization "
            f"process is running before removing it."
        )

    try:

        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                {
                    "pid": os.getpid(),
                    "created_at": time.time()
                },
                file
            )

        yield

    finally:

        lock_path.unlink(missing_ok=True)


# --------------------------------------------------
# Interrupted trial recovery
# --------------------------------------------------

def recover_interrupted_trials(
    study,
    allow_recovery=False
):

    running = study.get_trials(
        deepcopy=False,
        states=(TrialState.RUNNING,)
    )

    if not running:

        return 0

    if not allow_recovery:

        raise RuntimeError(
            f"Found {len(running)} RUNNING trials. "
            "Confirm that no other optimization "
            "process is active, then use "
            "--recover-interrupted."
        )

    recovered = 0

    for trial in running:

        study.tell(
            trial.number,
            state=TrialState.FAIL
        )

        recovered += 1

        print(
            f"Interrupted trial {trial.number} "
            f"marked as FAIL."
        )

    return recovered


# --------------------------------------------------
# Reference trial identification
# --------------------------------------------------

def find_reference_trials(study):

    return [
        trial
        for trial in study.get_trials(
            deepcopy=False
        )
        if trial.user_attrs.get(
            "trial_purpose"
        ) == "reference_configuration"
    ]


def get_completed_reference(study):

    completed = [
        trial
        for trial in find_reference_trials(study)
        if trial.state == TrialState.COMPLETE
    ]

    if len(completed) > 1:

        raise RuntimeError(
            "Multiple completed reference trials found."
        )

    return completed[0] if completed else None


# --------------------------------------------------
# Reference performance verification
# --------------------------------------------------

def verify_reference_performance(
    study,
    config,
    report_dir
):

    reference = get_completed_reference(study)

    if reference is None:

        raise RuntimeError(
            "Reference trial has not completed."
        )

    expected = config["reference"]

    if reference.params.get(
        "feature_config"
    ) != expected["feature_config"]:

        raise RuntimeError(
            "Reference feature configuration mismatch."
        )

    if reference.params.get(
        "rul_cap"
    ) != expected["rul_cap"]:

        raise RuntimeError(
            "Reference RUL cap mismatch."
        )

    metric_mapping = {
        "RMSE": "rmse",
        "MAE": "mae",
        "Mean_NASA_Score": "mean_nasa_score",
        "Critical_RMSE": "critical_rmse"
    }

    comparisons = {}

    print(
        "\n--- Reference Performance Verification ---"
    )

    for metric, config_key in metric_mapping.items():

        expected_value = float(
            expected[config_key]
        )

        observed_value = reference.user_attrs.get(
            metric
        )

        passed = (
            observed_value is not None
            and np.isfinite(observed_value)
            and np.isclose(
                observed_value,
                expected_value,
                rtol=1e-4,
                atol=1e-4
            )
        )

        comparisons[metric] = {
            "expected": expected_value,
            "observed": observed_value,
            "passed": bool(passed)
        }

        observed_text = (
            f"{observed_value:.6f}"
            if observed_value is not None
            else "Missing"
        )

        print(
            f"{metric}: "
            f"Expected={expected_value:.6f} | "
            f"Observed={observed_text} | "
            f"{'PASSED' if passed else 'FAILED'}"
        )

    passed = all(
        result["passed"]
        for result in comparisons.values()
    )

    payload = {
        "reference_trial": reference.number,
        "passed": passed,
        "relative_tolerance": 1e-4,
        "absolute_tolerance": 1e-4,
        "metrics": comparisons
    }

    path = report_dir / "reference_verification.json"

    path.write_text(
        json.dumps(
            json_safe(payload),
            indent=4,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    if not passed:

        raise RuntimeError(
            "Reference performance mismatch. "
            "Optimization stopped to protect "
            "experiment comparability."
        )

    print(
        "Reference performance verification passed!"
    )

    return payload


# --------------------------------------------------
# Trial completion callback
# --------------------------------------------------

def create_trial_callback(config):

    def callback(study, trial):

        save_study_artifacts(
            study,
            config
        )

        print(
            f"\nTrial {trial.number} finished | "
            f"State: {trial.state.name}",
            flush=True
        )

        completed = study.get_trials(
            deepcopy=False,
            states=(TrialState.COMPLETE,)
        )

        if completed:

            print(
                f"Best trial: {study.best_trial.number} | "
                f"Best RMSE: {study.best_value:.6f}",
                flush=True
            )

        gc.collect()

    return callback


# --------------------------------------------------
# Study summary
# --------------------------------------------------

def print_final_summary(study):

    summary = get_study_summary(study)

    print("\n--- Optimization Study Summary ---")

    for key, value in summary.items():

        print(
            f"{key.replace('_', ' ').title()}: "
            f"{value}"
        )


# --------------------------------------------------
# Session-aware sampler initialization
# --------------------------------------------------

def configure_session_sampler(study, config):
    """
    Initialize the TPE sampler with a session-specific
    seed to avoid replaying the same random sequence
    when resuming an existing optimization study.
    """

    sampler_config = config["sampler"]

    existing_trials = len(
        study.get_trials(deepcopy=False)
    )

    base_seed = int(sampler_config["seed"])

    session_seed = (
        base_seed + existing_trials
    ) % (2 ** 32)

    study.sampler = TPESampler(
        seed=session_seed,
        n_startup_trials=sampler_config[
            "n_startup_trials"
        ],
        multivariate=sampler_config[
            "multivariate"
        ]
    )

    study.set_user_attr(
        "last_session_sampler_seed",
        session_seed
    )

    study.set_user_attr(
        "last_session_starting_trial_count",
        existing_trials
    )

    print("\n--- Session Sampler Configuration ---")

    print(f"Base seed: {base_seed}")

    print(f"Existing trials: {existing_trials}")

    print(f"Session seed: {session_seed}")

    print("Session-aware TPE sampler initialized.")

    return session_seed

# --------------------------------------------------
# Optimization execution
# --------------------------------------------------

def run_optimization(
    config_path=CONFIG_PATH,
    n_trials=None,
    stage="pilot",
    recover_interrupted=False
):

    config = load_config(config_path)

    if n_trials is None:

        n_trials = config["trial_budget"][stage]

    if (
        isinstance(n_trials, bool)
        or not isinstance(n_trials, int)
        or n_trials <= 0
    ):

        raise ValueError(
            "Trial count must be a positive integer."
        )

    report_dir = resolve_project_path(
        config["artifacts"]["report_directory"]
    )

    start = time.perf_counter()

    with optimization_lock(report_dir):

        study, database_path = (
            create_or_load_study(config)
        )

        cache = None

        try:
            recover_interrupted_trials(
                study,
                allow_recovery=recover_interrupted
            )

            configure_session_sampler(
                study,
                config
            )

            cache = FoldDataCache(config)
        
            verify_study_data(
                study,
                cache.fingerprint
            )

            objective = (
                XGBoostOptimizationObjective(
                    config,
                    cache
                )
            )

            callback = create_trial_callback(
                config
            )

            remaining_trials = n_trials

            print("\n--- Optimization Run ---")

            print(
                f"Study: {study.study_name}"
            )

            print(
                f"Stage: {stage}"
            )

            print(
                f"Additional trial budget: {n_trials}"
            )

            print(
                f"Database: {database_path}"
            )

            print(
                f"Data fingerprint: "
                f"{cache.fingerprint}"
            )

            print(
                f"Development engines: "
                f"{cache.development['engine_id'].nunique()}"
            )

            print(
                f"Evaluation observations: "
                f"{len(cache.expected_points)}"
            )

            # Evaluate the reference before
            # allowing random optimization trials.

            reference = get_completed_reference(
                study
            )

            if reference is None:

                references = find_reference_trials(
                    study
                )

                waiting = [
                    trial
                    for trial in study.get_trials(
                        deepcopy=False
                    )
                    if trial.state == TrialState.WAITING
                ]

                if any(
                    trial.user_attrs.get(
                        "trial_purpose"
                    ) != "reference_configuration"
                    for trial in waiting
                ):

                    raise RuntimeError(
                        "Unexpected queued trial before "
                        "reference verification."
                    )

                waiting_references = [
                    trial
                    for trial in references
                    if trial.state == TrialState.WAITING
                ]

                if len(waiting_references) > 1:

                    raise RuntimeError(
                        "Multiple queued reference trials."
                    )

                if not waiting_references:

                    if references:

                        # Retry a previously failed
                        # reference with identical parameters.

                        previous = references[-1]

                        parameters = (
                            previous.system_attrs.get(
                                "fixed_params"
                            )
                            or previous.params
                        )

                        study.enqueue_trial(
                            parameters,
                            user_attrs={
                                "trial_purpose":
                                    "reference_configuration"
                            },
                            skip_if_exists=False
                        )

                    else:

                        enqueue_reference_trial(
                            study,
                            config
                        )

                print(
                    "\nRunning reference trial first..."
                )

                study.optimize(
                    objective,
                    n_trials=1,
                    n_jobs=1,
                    callbacks=[callback],
                    gc_after_trial=True
                )

                remaining_trials -= 1

            # Stop immediately if the reference
            # cannot reproduce the previous experiment.

            verify_reference_performance(
                study,
                config,
                report_dir
            )

            if remaining_trials > 0:

                print(
                    f"\nStarting {remaining_trials} "
                    f"additional optimization trials..."
                )

                study.optimize(
                    objective,
                    n_trials=remaining_trials,
                    n_jobs=1,
                    callbacks=[callback],
                    gc_after_trial=True
                )

        except KeyboardInterrupt:

            print(
                "\nOptimization interrupted by user. "
                "Completed trials remain in SQLite."
            )

        finally:

            try:

                save_study_artifacts(
                    study,
                    config
                )

                print_final_summary(study)

            finally:

                if cache is not None:

                    print(
                        f"Cached dataframe memory: "
                        f"{cache.memory_usage_mb():.2f} MB"
                    )

                    cache.clear()

                gc.collect()

                print(
                    f"Session runtime: "
                    f"{time.perf_counter() - start:.2f}s"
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
        "--stage",
        choices=[
            "pilot",
            "initial",
            "extended",
            "refinement"
        ],
        default="pilot"
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Number of additional trial attempts"
    )

    parser.add_argument(
        "--recover-interrupted",
        action="store_true",
        help=(
            "Mark abandoned RUNNING trials as FAIL. "
            "Use only when no other process is active."
        )
    )

    parser.add_argument(
        "--status",
        action="store_true"
    )

    args = parser.parse_args()

    if args.status:

        config = load_config(args.config)

        study, _ = create_or_load_study(
            config
        )

        print_final_summary(study)

        return

    run_optimization(
        config_path=args.config,
        n_trials=args.trials,
        stage=args.stage,
        recover_interrupted=(
            args.recover_interrupted
        )
    )


if __name__ == "__main__":

    main()
