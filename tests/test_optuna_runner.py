import json
import warnings

import optuna
import pytest

from optuna.samplers import TPESampler
from optuna.trial import TrialState

from src.models.optuna_optimizer import load_config

from src.models.optuna_runner import (
    configure_session_sampler,
    optimization_lock,
    recover_interrupted_trials,
    find_reference_trials,
    get_completed_reference,
    verify_reference_performance,
    create_trial_callback,
)


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def study():
    return optuna.create_study(
        direction="minimize"
    )


def simple_objective(trial):
    x = trial.suggest_float("x", -10, 10)
    return (x - 2.0) ** 2


def add_reference_trial(
    study,
    config,
    metric_overrides=None,
    parameter_overrides=None
):
    reference = config["reference"]

    parameters = {
        "feature_config": reference["feature_config"],
        "rul_cap": reference["rul_cap"],
    }

    if parameter_overrides:
        parameters.update(parameter_overrides)

    metrics = {
        "trial_purpose": "reference_configuration",
        "RMSE": reference["rmse"],
        "MAE": reference["mae"],
        "Mean_NASA_Score": reference["mean_nasa_score"],
        "Critical_RMSE": reference["critical_rmse"],
    }

    if metric_overrides:
        metrics.update(metric_overrides)

    distributions = {
        "feature_config":
            optuna.distributions.CategoricalDistribution(
                config["features"]["candidates"]
            ),
        "rul_cap":
            optuna.distributions.CategoricalDistribution(
                config["target"]["candidates"]
            ),
    }

    trial = optuna.trial.create_trial(
        state=TrialState.COMPLETE,
        value=metrics["RMSE"],
        params=parameters,
        distributions=distributions,
        user_attrs=metrics,
    )

    study.add_trial(trial)

    return study.trials[-1]


# --------------------------------------------------
# Session-aware sampler tests
# --------------------------------------------------

class TestSessionSampler:

    def test_fresh_study_seed(self, study, config):
        seed = configure_session_sampler(study, config)

        assert seed == config["sampler"]["seed"]

    def test_sampler_type(self, study, config):
        configure_session_sampler(study, config)

        assert isinstance(study.sampler, TPESampler)

    def test_existing_trials_change_seed(
        self, study, config
    ):
        study.optimize(simple_objective, n_trials=5)

        seed = configure_session_sampler(study, config)

        assert seed == config["sampler"]["seed"] + 5

    def test_current_study_size_seed(
        self, study, config
    ):
        study.optimize(simple_objective, n_trials=35)

        seed = configure_session_sampler(study, config)

        assert seed == 77

    def test_session_metadata(self, study, config):
        study.optimize(simple_objective, n_trials=3)

        seed = configure_session_sampler(study, config)

        assert study.user_attrs[
            "last_session_sampler_seed"
        ] == seed

        assert study.user_attrs[
            "last_session_starting_trial_count"
        ] == 3

    def test_existing_trials_preserved(
        self, study, config
    ):
        study.optimize(simple_objective, n_trials=5)

        before = study.trials

        configure_session_sampler(study, config)

        after = study.trials

        assert before == after

    def test_best_value_preserved(
        self, study, config
    ):
        study.optimize(simple_objective, n_trials=5)

        best_before = study.best_value

        configure_session_sampler(study, config)

        assert study.best_value == best_before

    def test_seed_wraparound(self, study, config):
        config["sampler"]["seed"] = 2 ** 32 - 1

        study.optimize(simple_objective, n_trials=2)

        seed = configure_session_sampler(study, config)

        assert seed == 1

    def test_same_session_state_reproducible(
        self, config
    ):
        first = optuna.create_study()
        second = optuna.create_study()

        configure_session_sampler(first, config)
        configure_session_sampler(second, config)

        first.optimize(simple_objective, n_trials=3)
        second.optimize(simple_objective, n_trials=3)

        assert [
            trial.params for trial in first.trials
        ] == [
            trial.params for trial in second.trials
        ]

    def test_resumed_sampling_does_not_replay_startup(
        self, config
    ):
        first = optuna.create_study()

        configure_session_sampler(first, config)

        first.optimize(simple_objective, n_trials=3)

        original = [
            trial.params["x"]
            for trial in first.trials
        ]

        configure_session_sampler(first, config)

        first.optimize(simple_objective, n_trials=3)

        resumed = [
            trial.params["x"]
            for trial in first.trials[3:]
        ]

        assert original != resumed


# --------------------------------------------------
# Optimization lock tests
# --------------------------------------------------

class TestOptimizationLock:

    def test_lock_created(self, tmp_path):
        lock_path = tmp_path / "optimization.lock"

        with optimization_lock(tmp_path):
            assert lock_path.exists()

    def test_lock_removed_after_completion(
        self, tmp_path
    ):
        with optimization_lock(tmp_path):
            pass

        assert not (
            tmp_path / "optimization.lock"
        ).exists()

    def test_lock_metadata(self, tmp_path):
        with optimization_lock(tmp_path):
            payload = json.loads(
                (
                    tmp_path / "optimization.lock"
                ).read_text(encoding="utf-8")
            )

            assert payload["pid"] > 0
            assert payload["created_at"] > 0

    def test_concurrent_lock_rejected(self, tmp_path):
        with optimization_lock(tmp_path):
            with pytest.raises(
                RuntimeError,
                match="lock already exists"
            ):
                with optimization_lock(tmp_path):
                    pass

    def test_lock_removed_after_exception(
        self, tmp_path
    ):
        with pytest.raises(ValueError):
            with optimization_lock(tmp_path):
                raise ValueError("Simulated failure")

        assert not (
            tmp_path / "optimization.lock"
        ).exists()

    def test_lock_removed_after_interrupt(
        self, tmp_path
    ):
        with pytest.raises(KeyboardInterrupt):
            with optimization_lock(tmp_path):
                raise KeyboardInterrupt()

        assert not (
            tmp_path / "optimization.lock"
        ).exists()

    def test_nested_directory_created(self, tmp_path):
        directory = tmp_path / "nested" / "reports"

        with optimization_lock(directory):
            assert directory.exists()

    def test_lock_can_be_reacquired(self, tmp_path):
        with optimization_lock(tmp_path):
            pass

        with optimization_lock(tmp_path):
            assert (
                tmp_path / "optimization.lock"
            ).exists()

    def test_existing_lock_not_deleted(self, tmp_path):
        lock_path = tmp_path / "optimization.lock"

        lock_path.write_text(
            "existing lock",
            encoding="utf-8"
        )

        with pytest.raises(RuntimeError):
            with optimization_lock(tmp_path):
                pass

        assert lock_path.exists()

        assert lock_path.read_text(
            encoding="utf-8"
        ) == "existing lock"


# --------------------------------------------------
# Interrupted trial recovery tests
# --------------------------------------------------

class TestInterruptedTrialRecovery:

    def test_empty_study(self, study):
        assert recover_interrupted_trials(study) == 0

    def test_completed_trials_untouched(self, study):
        study.optimize(simple_objective, n_trials=3)

        assert recover_interrupted_trials(study) == 0

        assert all(
            trial.state == TrialState.COMPLETE
            for trial in study.trials
        )

    def test_recovery_requires_permission(self, study):
        study.ask()

        with pytest.raises(
            RuntimeError,
            match="RUNNING trials"
        ):
            recover_interrupted_trials(study)

    def test_running_trial_recovered(self, study):
        study.ask()

        recovered = recover_interrupted_trials(
            study,
            allow_recovery=True
        )

        assert recovered == 1

        assert study.trials[0].state == TrialState.FAIL

    def test_multiple_running_trials(self, study):
        study.ask()
        study.ask()
        study.ask()

        recovered = recover_interrupted_trials(
            study,
            allow_recovery=True
        )

        assert recovered == 3

        assert all(
            trial.state == TrialState.FAIL
            for trial in study.trials
        )

    def test_recovery_preserves_completed_trials(
        self, study
    ):
        study.optimize(simple_objective, n_trials=2)

        best_before = study.best_value

        study.ask()

        recover_interrupted_trials(
            study,
            allow_recovery=True
        )

        assert study.best_value == best_before

        assert study.trials[0].state == TrialState.COMPLETE
        assert study.trials[1].state == TrialState.COMPLETE
        assert study.trials[2].state == TrialState.FAIL

    def test_recovery_is_idempotent(self, study):
        study.ask()

        first = recover_interrupted_trials(
            study,
            allow_recovery=True
        )

        second = recover_interrupted_trials(
            study,
            allow_recovery=True
        )

        assert first == 1
        assert second == 0

    def test_waiting_trial_preserved(self, study):
        study.enqueue_trial({"x": 1.0})

        recovered = recover_interrupted_trials(
            study,
            allow_recovery=True
        )

        assert recovered == 0

        assert study.trials[0].state == TrialState.WAITING


# --------------------------------------------------
# Reference trial identification tests
# --------------------------------------------------

class TestReferenceIdentification:

    def test_no_reference(self, study):
        assert find_reference_trials(study) == []

    def test_no_completed_reference(self, study):
        assert get_completed_reference(study) is None

    def test_reference_identified(self, study, config):
        add_reference_trial(study, config)

        references = find_reference_trials(study)

        assert len(references) == 1

        assert references[0].number == 0

    def test_nonreference_trials_ignored(
        self, study, config
    ):
        study.optimize(simple_objective, n_trials=2)

        add_reference_trial(study, config)

        references = find_reference_trials(study)

        assert len(references) == 1

        assert references[0].number == 2

    def test_completed_reference_returned(
        self, study, config
    ):
        add_reference_trial(study, config)

        reference = get_completed_reference(study)

        assert reference is not None

        assert reference.state == TrialState.COMPLETE

    def test_waiting_reference_not_completed(
        self, study
    ):
        study.enqueue_trial(
            {"x": 1.0},
            user_attrs={
                "trial_purpose":
                    "reference_configuration"
            }
        )

        assert len(find_reference_trials(study)) == 1

        assert get_completed_reference(study) is None

    def test_multiple_completed_references_rejected(
        self, study, config
    ):
        add_reference_trial(study, config)
        add_reference_trial(study, config)

        with pytest.raises(
            RuntimeError,
            match="Multiple completed reference"
        ):
            get_completed_reference(study)


# --------------------------------------------------
# Reference performance verification tests
# --------------------------------------------------

class TestReferenceVerification:

    def test_matching_reference_passes(
        self, study, config, tmp_path
    ):
        add_reference_trial(study, config)

        result = verify_reference_performance(
            study,
            config,
            tmp_path
        )

        assert result["passed"] is True

    def test_reference_report_saved(
        self, study, config, tmp_path
    ):
        add_reference_trial(study, config)

        verify_reference_performance(
            study,
            config,
            tmp_path
        )

        report_path = (
            tmp_path / "reference_verification.json"
        )

        assert report_path.exists()

        payload = json.loads(
            report_path.read_text(encoding="utf-8")
        )

        assert payload["passed"] is True
        assert payload["reference_trial"] == 0

        assert len(payload["metrics"]) == 4

    def test_missing_reference_rejected(
        self, study, config, tmp_path
    ):
        with pytest.raises(
            RuntimeError,
            match="Reference trial has not completed"
        ):
            verify_reference_performance(
                study,
                config,
                tmp_path
            )

    @pytest.mark.parametrize(
        "metric",
        [
            "RMSE",
            "MAE",
            "Mean_NASA_Score",
            "Critical_RMSE",
        ]
    )
    def test_metric_mismatch_rejected(
        self, study, config, tmp_path, metric
    ):
        add_reference_trial(
            study,
            config,
            metric_overrides={metric: 99999.0}
        )

        with pytest.raises(
            RuntimeError,
            match="Reference performance mismatch"
        ):
            verify_reference_performance(
                study,
                config,
                tmp_path
            )

    def test_small_numeric_difference_allowed(
        self, study, config, tmp_path
    ):
        add_reference_trial(
            study,
            config,
            metric_overrides={
                "RMSE": config["reference"]["rmse"] + 0.00001
            }
        )

        result = verify_reference_performance(
            study,
            config,
            tmp_path
        )

        assert result["passed"] is True

    def test_feature_mismatch_rejected(
        self, study, config, tmp_path
    ):
        add_reference_trial(
            study,
            config,
            parameter_overrides={
                "feature_config": "F7"
            }
        )

        with pytest.raises(
            RuntimeError,
            match="feature configuration mismatch"
        ):
            verify_reference_performance(
                study,
                config,
                tmp_path
            )

    def test_rul_cap_mismatch_rejected(
        self, study, config, tmp_path
    ):
        add_reference_trial(
            study,
            config,
            parameter_overrides={
                "rul_cap": 125
            }
        )

        with pytest.raises(
            RuntimeError,
            match="RUL cap mismatch"
        ):
            verify_reference_performance(
                study,
                config,
                tmp_path
            )

    def test_failed_verification_report_saved(
        self, study, config, tmp_path
    ):
        add_reference_trial(
            study,
            config,
            metric_overrides={"RMSE": 999.0}
        )

        with pytest.raises(RuntimeError):
            verify_reference_performance(
                study,
                config,
                tmp_path
            )

        payload = json.loads(
            (
                tmp_path / "reference_verification.json"
            ).read_text(encoding="utf-8")
        )

        assert payload["passed"] is False

        assert payload["metrics"]["RMSE"][
            "passed"
        ] is False


# --------------------------------------------------
# Persistent study tests
# --------------------------------------------------

class TestPersistentStudy:

    def test_sqlite_resume(self, tmp_path, config):
        database = tmp_path / "test_study.db"

        storage = f"sqlite:///{database.as_posix()}"

        first = optuna.create_study(
            study_name="runner_test",
            storage=storage,
            direction="minimize"
        )

        configure_session_sampler(first, config)

        first.optimize(simple_objective, n_trials=3)

        second = optuna.load_study(
            study_name="runner_test",
            storage=storage
        )

        assert len(second.trials) == 3

        seed = configure_session_sampler(
            second,
            config
        )

        assert seed == 45

        second.optimize(simple_objective, n_trials=2)

        assert len(second.trials) == 5

        assert all(
            trial.state == TrialState.COMPLETE
            for trial in second.trials
        )

    def test_sqlite_best_trial_preserved(
        self, tmp_path, config
    ):
        database = tmp_path / "best_trial.db"

        storage = f"sqlite:///{database.as_posix()}"

        first = optuna.create_study(
            study_name="best_trial_test",
            storage=storage,
            direction="minimize"
        )

        first.optimize(simple_objective, n_trials=5)

        best_before = first.best_value

        resumed = optuna.load_study(
            study_name="best_trial_test",
            storage=storage
        )

        configure_session_sampler(resumed, config)

        assert resumed.best_value == best_before

    def test_sqlite_interrupted_trial_recovery(
        self, tmp_path
    ):
        database = tmp_path / "recovery.db"

        storage = f"sqlite:///{database.as_posix()}"

        first = optuna.create_study(
            study_name="recovery_test",
            storage=storage
        )

        first.ask()

        resumed = optuna.load_study(
            study_name="recovery_test",
            storage=storage
        )

        recovered = recover_interrupted_trials(
            resumed,
            allow_recovery=True
        )

        assert recovered == 1

        assert resumed.trials[0].state == TrialState.FAIL


# --------------------------------------------------
# Callback tests
# --------------------------------------------------

class TestTrialCallback:

    def test_callback_saves_artifacts(
        self, study, config, monkeypatch
    ):
        calls = []

        def fake_save(current_study, current_config):
            calls.append(
                (current_study, current_config)
            )

        monkeypatch.setattr(
            "src.models.optuna_runner.save_study_artifacts",
            fake_save
        )

        callback = create_trial_callback(config)

        study.optimize(
            simple_objective,
            n_trials=1,
            callbacks=[callback]
        )

        assert len(calls) == 1
        assert calls[0][0] is study

    def test_callback_runs_after_every_trial(
        self, study, config, monkeypatch
    ):
        calls = []

        def fake_save(current_study, current_config):
            calls.append(len(current_study.trials))

        monkeypatch.setattr(
            "src.models.optuna_runner.save_study_artifacts",
            fake_save
        )

        callback = create_trial_callback(config)

        study.optimize(
            simple_objective,
            n_trials=3,
            callbacks=[callback]
        )

        assert calls == [1, 2, 3]

    def test_callback_handles_pruned_trial(
        self, study, config, monkeypatch
    ):
        calls = []

        def fake_save(current_study, current_config):
            calls.append(len(current_study.trials))

        def pruned_objective(trial):
            raise optuna.TrialPruned()

        monkeypatch.setattr(
            "src.models.optuna_runner.save_study_artifacts",
            fake_save
        )

        callback = create_trial_callback(config)

        study.optimize(
            pruned_objective,
            n_trials=1,
            callbacks=[callback]
        )

        assert calls == [1]

        assert study.trials[0].state == TrialState.PRUNED