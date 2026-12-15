import copy

import optuna
import pytest

from optuna.trial import TrialState

from src.models.optuna_optimizer import load_config

from src.models.optuna_warmstart import (
    SOURCE_CONFIG,
    TARGET_CONFIG,
    build_target_distributions,
    check_parameter_compatibility,
    parameter_signature,
    validate_historical_trial,
    prepare_historical_trials,
    verify_study_compatibility,
)


# --------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------

@pytest.fixture
def source_config():
    return load_config(SOURCE_CONFIG)


@pytest.fixture
def target_config():
    return load_config(TARGET_CONFIG)


@pytest.fixture
def parameters():
    return {
        "feature_config": "F5",
        "rul_cap": 175,
        "learning_rate": 0.034,
        "max_depth": 8,
        "min_child_weight": 22.0,
        "subsample": 0.62,
        "colsample_bytree": 0.71,
        "reg_alpha": 0.0014,
        "reg_lambda": 50.0,
        "gamma": 0.57,
        "max_bin": 128,
    }


def make_trial(
    config,
    parameters,
    metric_overrides=None,
    state=TrialState.COMPLETE,
    intermediate_values=None,
    objective=32.27
):
    attributes = {
        "RMSE": 32.27,
        "MAE": 20.78,
        "Mean_NASA_Score": 1792.96,
        "Critical_RMSE": 5.82,
        "completed_folds": 5,
        "Unique_Engines": 80,
        "Number_of_Predictions": 400,
    }

    if metric_overrides:
        attributes.update(metric_overrides)

    if intermediate_values is None:
        intermediate_values = {
            0: 29.0,
            1: 34.0,
            2: 33.0,
            3: 32.5,
            4: objective,
        }

    return optuna.trial.create_trial(
        state=state,
        value=(
            objective
            if state == TrialState.COMPLETE
            else None
        ),
        params=parameters,
        distributions=build_target_distributions(config),
        user_attrs=attributes,
        intermediate_values=intermediate_values,
    )


@pytest.fixture
def source_study():
    study = optuna.create_study(
        study_name="source_test",
        direction="minimize"
    )

    study.set_user_attr(
        "data_fingerprint",
        "test_fingerprint"
    )

    return study


@pytest.fixture
def target_study(target_config, parameters):
    study = optuna.create_study(
        study_name="target_test",
        direction="minimize"
    )

    study.set_user_attr(
        "data_fingerprint",
        "test_fingerprint"
    )

    reference_parameters = dict(parameters)

    reference_parameters.update({
        "learning_rate": 0.03,
        "max_depth": 6,
        "min_child_weight": 5.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "gamma": 0.0,
        "max_bin": 256,
    })

    study.add_trial(
        make_trial(
            target_config,
            reference_parameters,
            metric_overrides={
                "trial_purpose": "reference_configuration"
            }
        )
    )

    return study


# --------------------------------------------------
# Distribution tests
# --------------------------------------------------

class TestDistributions:

    def test_parameter_count(self, target_config):
        distributions = build_target_distributions(
            target_config
        )

        assert len(distributions) == 11

    def test_feature_choices(self, target_config):
        distributions = build_target_distributions(
            target_config
        )

        assert distributions[
            "feature_config"
        ].choices == ("F5",)

    def test_rul_cap_choices(self, target_config):
        distributions = build_target_distributions(
            target_config
        )

        assert distributions["rul_cap"].choices == (
            160, 165, 170, 175, 180, 185, 190
        )

    def test_learning_rate_log_scale(
        self, target_config
    ):
        distributions = build_target_distributions(
            target_config
        )

        assert distributions["learning_rate"].log

    def test_max_depth_integer(self, target_config):
        distributions = build_target_distributions(
            target_config
        )

        assert isinstance(
            distributions["max_depth"],
            optuna.distributions.IntDistribution
        )

    def test_max_bin_categorical(self, target_config):
        distributions = build_target_distributions(
            target_config
        )

        assert distributions["max_bin"].choices == (
            128, 256, 512
        )

    def test_unsupported_distribution(
        self, target_config
    ):
        target_config["search_space"][
            "learning_rate"
        ]["type"] = "unsupported"

        with pytest.raises(ValueError):
            build_target_distributions(target_config)


# --------------------------------------------------
# Parameter compatibility tests
# --------------------------------------------------

class TestParameterCompatibility:

    def test_valid_parameters(
        self, target_config, parameters
    ):
        distributions = build_target_distributions(
            target_config
        )

        valid, reason = check_parameter_compatibility(
            parameters,
            distributions
        )

        assert valid
        assert reason == "compatible"

    @pytest.mark.parametrize(
        "name,value",
        [
            ("feature_config", "F7"),
            ("rul_cap", 200),
            ("rul_cap", "uncapped"),
            ("learning_rate", 0.2),
            ("max_depth", 4),
            ("max_depth", 10),
            ("min_child_weight", 1.0),
            ("subsample", 0.95),
            ("colsample_bytree", 0.3),
            ("reg_alpha", 2.0),
            ("reg_lambda", 0.01),
            ("gamma", 6.0),
            ("max_bin", 1024),
        ]
    )
    def test_outside_search_space(
        self,
        target_config,
        parameters,
        name,
        value
    ):
        parameters[name] = value

        valid, reason = check_parameter_compatibility(
            parameters,
            build_target_distributions(target_config)
        )

        assert not valid
        assert reason == f"{name}_outside_search_space"

    @pytest.mark.parametrize(
        "value",
        [
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            "0.03",
            None,
        ]
    )
    def test_invalid_numeric_values(
        self,
        target_config,
        parameters,
        value
    ):
        parameters["learning_rate"] = value

        valid, reason = check_parameter_compatibility(
            parameters,
            build_target_distributions(target_config)
        )

        assert not valid
        assert reason == "learning_rate_invalid_value"

    def test_noninteger_depth(
        self, target_config, parameters
    ):
        parameters["max_depth"] = 7.5

        valid, reason = check_parameter_compatibility(
            parameters,
            build_target_distributions(target_config)
        )

        assert not valid
        assert reason == "max_depth_not_integer"

    def test_missing_parameter(
        self, target_config, parameters
    ):
        parameters.pop("gamma")

        valid, reason = check_parameter_compatibility(
            parameters,
            build_target_distributions(target_config)
        )

        assert not valid
        assert reason == "parameter_schema_mismatch"

    def test_extra_parameter(
        self, target_config, parameters
    ):
        parameters["unexpected"] = 1

        valid, reason = check_parameter_compatibility(
            parameters,
            build_target_distributions(target_config)
        )

        assert not valid
        assert reason == "parameter_schema_mismatch"

    def test_signature_order_independent(
        self, parameters
    ):
        reversed_parameters = dict(
            reversed(list(parameters.items()))
        )

        assert parameter_signature(
            parameters
        ) == parameter_signature(
            reversed_parameters
        )

    def test_different_parameter_signature(
        self, parameters
    ):
        modified = dict(parameters)
        modified["max_depth"] = 9

        assert parameter_signature(
            parameters
        ) != parameter_signature(modified)


# --------------------------------------------------
# Historical trial validation tests
# --------------------------------------------------

class TestHistoricalValidation:

    def test_valid_completed_trial(
        self, source_config, parameters
    ):
        trial = make_trial(
            source_config,
            parameters
        )

        assert validate_historical_trial(
            trial, 5
        ) == (True, "valid")

    def test_pruned_trial_rejected(
        self, source_config, parameters
    ):
        trial = make_trial(
            source_config,
            parameters,
            state=TrialState.PRUNED
        )

        assert validate_historical_trial(
            trial, 5
        ) == (False, "not_completed")

    @pytest.mark.parametrize(
        "metric",
        [
            "RMSE",
            "MAE",
            "Mean_NASA_Score",
            "Critical_RMSE",
        ]
    )
    def test_invalid_metric(
        self, source_config, parameters, metric
    ):
        trial = make_trial(
            source_config,
            parameters,
            metric_overrides={metric: -1.0}
        )

        valid, reason = validate_historical_trial(
            trial, 5
        )

        assert not valid
        assert reason == f"invalid_{metric}"

    def test_objective_metric_mismatch(
        self, source_config, parameters
    ):
        trial = make_trial(
            source_config,
            parameters,
            objective=40.0
        )

        assert validate_historical_trial(
            trial, 5
        ) == (False, "objective_metric_mismatch")

    def test_incomplete_folds(
        self, source_config, parameters
    ):
        trial = make_trial(
            source_config,
            parameters,
            metric_overrides={"completed_folds": 4}
        )

        assert validate_historical_trial(
            trial, 5
        ) == (False, "incomplete_folds")

    def test_missing_intermediate_values(
        self, source_config, parameters
    ):
        trial = make_trial(
            source_config,
            parameters,
            intermediate_values={0: 30.0}
        )

        assert validate_historical_trial(
            trial, 5
        ) == (
            False,
            "incomplete_intermediate_values"
        )

    def test_invalid_engine_count(
        self, source_config, parameters
    ):
        trial = make_trial(
            source_config,
            parameters,
            metric_overrides={"Unique_Engines": 79}
        )

        assert validate_historical_trial(
            trial, 5
        ) == (False, "unexpected_engine_count")

    def test_invalid_prediction_count(
        self, source_config, parameters
    ):
        trial = make_trial(
            source_config,
            parameters,
            metric_overrides={
                "Number_of_Predictions": 399
            }
        )

        assert validate_historical_trial(
            trial, 5
        ) == (False, "unexpected_prediction_count")


# --------------------------------------------------
# Study compatibility tests
# --------------------------------------------------

class TestStudyCompatibility:

    def test_compatible_studies(
        self,
        source_study,
        target_study,
        source_config,
        target_config
    ):
        fingerprint = verify_study_compatibility(
            source_study,
            target_study,
            source_config,
            target_config
        )

        assert fingerprint == "test_fingerprint"

    def test_fingerprint_mismatch(
        self,
        source_study,
        target_study,
        source_config,
        target_config
    ):
        target_study.set_user_attr(
            "data_fingerprint",
            "different"
        )

        with pytest.raises(
            RuntimeError,
            match="fingerprints do not match"
        ):
            verify_study_compatibility(
                source_study,
                target_study,
                source_config,
                target_config
            )

    def test_missing_fingerprint(
        self,
        source_study,
        target_study,
        source_config,
        target_config
    ):
        source_study.set_user_attr(
            "data_fingerprint",
            None
        )

        with pytest.raises(
            RuntimeError,
            match="Missing study data fingerprint"
        ):
            verify_study_compatibility(
                source_study,
                target_study,
                source_config,
                target_config
            )

    @pytest.mark.parametrize(
        "section,key,value",
        [
            ("training", "n_jobs", 4),
            ("evaluation", "critical_rul_threshold", 30),
            ("experiment", "random_state", 99),
            ("experiment", "n_folds", 3),
            ("experiment", "subset", "FD002"),
        ]
    )
    def test_incompatible_configuration(
        self,
        source_study,
        target_study,
        source_config,
        target_config,
        section,
        key,
        value
    ):
        target_config[section][key] = value

        with pytest.raises(RuntimeError):
            verify_study_compatibility(
                source_study,
                target_study,
                source_config,
                target_config
            )

    def test_same_study_rejected(
        self,
        source_study,
        source_config,
        target_config
    ):
        with pytest.raises(ValueError):
            verify_study_compatibility(
                source_study,
                source_study,
                source_config,
                target_config
            )

    def test_same_database_rejected(
        self,
        source_study,
        target_study,
        source_config,
        target_config
    ):
        target_config["study"]["storage_path"] = (
            source_config["study"]["storage_path"]
        )

        with pytest.raises(ValueError):
            verify_study_compatibility(
                source_study,
                target_study,
                source_config,
                target_config
            )

    def test_running_trial_rejected(
        self,
        source_study,
        target_study,
        source_config,
        target_config
    ):
        source_study.ask()

        with pytest.raises(
            RuntimeError,
            match="RUNNING trials"
        ):
            verify_study_compatibility(
                source_study,
                target_study,
                source_config,
                target_config
            )


# --------------------------------------------------
# Historical import preparation tests
# --------------------------------------------------

class TestImportPreparation:

    def test_compatible_trial_selected(
        self,
        source_study,
        target_study,
        source_config,
        target_config,
        parameters
    ):
        source_study.add_trial(
            make_trial(source_config, parameters)
        )

        candidates, skipped = prepare_historical_trials(
            source_study,
            target_study,
            target_config
        )

        assert len(candidates) == 1
        assert skipped == []

    def test_duplicate_trials_filtered(
        self,
        source_study,
        target_study,
        source_config,
        target_config,
        parameters
    ):
        for _ in range(2):
            source_study.add_trial(
                make_trial(source_config, parameters)
            )

        candidates, skipped = prepare_historical_trials(
            source_study,
            target_study,
            target_config
        )

        assert len(candidates) == 1
        assert len(skipped) == 1
        assert skipped[0]["reason"] == (
            "duplicate_configuration"
        )

    def test_reference_filtered(
        self,
        source_study,
        target_study,
        source_config,
        target_config,
        parameters
    ):
        source_study.add_trial(
            make_trial(
                source_config,
                parameters,
                metric_overrides={
                    "trial_purpose":
                        "reference_configuration"
                }
            )
        )

        candidates, skipped = prepare_historical_trials(
            source_study,
            target_study,
            target_config
        )

        assert candidates == []
        assert skipped[0]["reason"] == (
            "reference_already_reproduced"
        )

    def test_incompatible_trial_filtered(
        self,
        source_study,
        target_study,
        source_config,
        target_config,
        parameters
    ):
        parameters["feature_config"] = "F7"

        source_study.add_trial(
            make_trial(source_config, parameters)
        )

        candidates, skipped = prepare_historical_trials(
            source_study,
            target_study,
            target_config
        )

        assert candidates == []
        assert skipped[0]["reason"] == (
            "feature_config_outside_search_space"
        )

    def test_import_provenance(
        self,
        source_study,
        target_study,
        source_config,
        target_config,
        parameters
    ):
        source_study.add_trial(
            make_trial(source_config, parameters)
        )

        candidates, _ = prepare_historical_trials(
            source_study,
            target_study,
            target_config
        )

        attributes = candidates[0]["trial"].user_attrs

        assert attributes["imported_historical_trial"]
        assert attributes["source_trial_number"] == 0
        assert attributes["source_study"] == "source_test"
        assert attributes["trial_purpose"] == (
            "historical_warmstart"
        )

    def test_import_preserves_metrics(
        self,
        source_study,
        target_study,
        source_config,
        target_config,
        parameters
    ):
        source_study.add_trial(
            make_trial(source_config, parameters)
        )

        candidates, _ = prepare_historical_trials(
            source_study,
            target_study,
            target_config
        )

        imported = candidates[0]["trial"]
        original = source_study.trials[0]

        assert imported.value == original.value
        assert imported.params == original.params

        assert imported.intermediate_values == (
            original.intermediate_values
        )

        assert imported.user_attrs["Critical_RMSE"] == (
            original.user_attrs["Critical_RMSE"]
        )

    def test_import_is_idempotent(
        self,
        source_study,
        target_study,
        source_config,
        target_config,
        parameters
    ):
        source_study.add_trial(
            make_trial(source_config, parameters)
        )

        candidates, _ = prepare_historical_trials(
            source_study,
            target_study,
            target_config
        )

        target_study.add_trial(candidates[0]["trial"])

        candidates, skipped = prepare_historical_trials(
            source_study,
            target_study,
            target_config
        )

        assert candidates == []
        assert skipped[0]["reason"] == (
            "duplicate_configuration"
        )

    def test_preview_does_not_add_trials(
        self,
        source_study,
        target_study,
        source_config,
        target_config,
        parameters
    ):
        source_study.add_trial(
            make_trial(source_config, parameters)
        )

        before = copy.deepcopy(target_study.trials)

        prepare_historical_trials(
            source_study,
            target_study,
            target_config
        )

        assert target_study.trials == before

    def test_imported_distributions_match_target(
        self,
        source_study,
        target_study,
        source_config,
        target_config,
        parameters
    ):
        source_study.add_trial(
            make_trial(source_config, parameters)
        )

        candidates, _ = prepare_historical_trials(
            source_study,
            target_study,
            target_config
        )

        assert candidates[0]["trial"].distributions == (
            build_target_distributions(target_config)
        )