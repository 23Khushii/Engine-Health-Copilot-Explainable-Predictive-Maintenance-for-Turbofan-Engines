
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from src.models.sample_weighting import (
    WeightingConfig,
    WEIGHTING_CONFIGS,
    get_weighting_config,
    validate_rul_values,
    assign_degradation_stage,
    calculate_sample_weights,
    summarize_sample_weights,
    calculate_effective_sample_size,
)


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def sample_rul():

    return np.array([
        0, 10, 25,
        26, 40, 50,
        51, 75, 100,
        101, 150, 200,
    ], dtype=np.float64)


@pytest.fixture
def boundary_rul():

    return np.array([
        0, 25, 26, 50,
        51, 100, 101, 361,
    ], dtype=np.float64)


# --------------------------------------------------
# Configuration tests
# --------------------------------------------------

class TestWeightingConfig:

    def test_default_configuration(self):

        config = WeightingConfig()

        assert config.name == "W0"
        assert config.critical_weight == 1.0
        assert config.near_failure_weight == 1.0
        assert config.degradation_weight == 1.0
        assert config.healthy_weight == 1.0
        assert config.normalize is True

    def test_configuration_count(self):

        assert len(WEIGHTING_CONFIGS) == 5

        assert set(WEIGHTING_CONFIGS) == {
            "W0", "W1", "W2", "W3", "W4"
        }

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("W0", (1, 1, 1, 1)),
            ("W1", (2, 1.5, 1, 1)),
            ("W2", (3, 2, 1.5, 1)),
            ("W3", (4, 3, 2, 1)),
            ("W4", (6, 4, 2, 1)),
        ]
    )
    def test_predefined_weights(self, name, expected):

        config = get_weighting_config(name)

        actual = (
            config.critical_weight,
            config.near_failure_weight,
            config.degradation_weight,
            config.healthy_weight,
        )

        assert actual == expected
        assert config.name == name
        assert config.normalize is True

    @pytest.mark.parametrize(
        "invalid_weight",
        [
            0,
            -1,
            np.nan,
            np.inf,
            -np.inf,
            True,
            np.bool_(False),
            "2",
            None,
        ]
    )
    def test_invalid_weights(self, invalid_weight):

        with pytest.raises(ValueError):

            WeightingConfig(
                critical_weight=invalid_weight
            )

    @pytest.mark.parametrize(
        "name",
        ["", " ", None, 123]
    )
    def test_invalid_configuration_name(self, name):

        with pytest.raises(ValueError):

            WeightingConfig(name=name)

    @pytest.mark.parametrize(
        "weights",
        [
            (1, 2, 1, 1),
            (3, 1, 2, 1),
            (4, 3, 1, 2),
        ]
    )
    def test_non_monotonic_weights(self, weights):

        with pytest.raises(ValueError):

            WeightingConfig(
                critical_weight=weights[0],
                near_failure_weight=weights[1],
                degradation_weight=weights[2],
                healthy_weight=weights[3],
            )

    @pytest.mark.parametrize(
        "normalize",
        [1, "True", None, np.bool_(True)]
    )
    def test_invalid_normalization_flag(self, normalize):

        with pytest.raises(ValueError):

            WeightingConfig(normalize=normalize)

    def test_configuration_is_immutable(self):

        config = WeightingConfig()

        with pytest.raises(FrozenInstanceError):

            config.critical_weight = 10

    def test_configuration_serialization(self):

        config = get_weighting_config("W3")

        restored = WeightingConfig(
            **config.to_dict()
        )

        assert restored == config

    def test_custom_configuration(self):

        config = WeightingConfig(
            name="Custom",
            critical_weight=5,
            near_failure_weight=3,
            degradation_weight=2,
            healthy_weight=1,
        )

        assert get_weighting_config(config) is config

    def test_unknown_configuration(self):

        with pytest.raises(ValueError):

            get_weighting_config("W99")

    @pytest.mark.parametrize(
        "config",
        [None, 1, {}, []]
    )
    def test_invalid_configuration_type(self, config):

        with pytest.raises(TypeError):

            get_weighting_config(config)


# --------------------------------------------------
# RUL validation tests
# --------------------------------------------------

class TestRULValidation:

    @pytest.mark.parametrize(
        "values",
        [
            [0, 25, 100],
            (0, 25, 100),
            np.array([0, 25, 100]),
            pd.Series([0, 25, 100]),
        ]
    )
    def test_valid_inputs(self, values):

        result = validate_rul_values(values)

        np.testing.assert_array_equal(
            result,
            np.array([0, 25, 100], dtype=np.float64)
        )

        assert result.dtype == np.float64

    @pytest.mark.parametrize(
        "values",
        [
            [],
            [0, -1, 25],
            [0, np.nan],
            [0, np.inf],
            [0, -np.inf],
            ["0", "25"],
            [True, False],
            [1 + 2j],
            [None],
            [[0, 25], [50, 100]],
            25,
            None,
        ]
    )
    def test_invalid_inputs(self, values):

        with pytest.raises(ValueError):

            validate_rul_values(values)

    def test_fractional_rul_values(self):

        values = [0.5, 25.5, 100.5]

        result = validate_rul_values(values)

        np.testing.assert_array_equal(
            result,
            values
        )

    def test_large_rul_values(self):

        values = [0, 361, 1000, 100000]

        result = validate_rul_values(values)

        np.testing.assert_array_equal(
            result,
            values
        )


# --------------------------------------------------
# Degradation stage tests
# --------------------------------------------------

class TestDegradationStages:

    def test_stage_boundaries(self, boundary_rul):

        expected = [
            "Critical",
            "Critical",
            "Near_Failure",
            "Near_Failure",
            "Degradation",
            "Degradation",
            "Early_Life",
            "Early_Life",
        ]

        result = assign_degradation_stage(
            boundary_rul
        )

        np.testing.assert_array_equal(
            result,
            expected
        )

    def test_fractional_boundaries(self):

        values = [
            25.0,
            25.0001,
            50.0,
            50.0001,
            100.0,
            100.0001,
        ]

        expected = [
            "Critical",
            "Near_Failure",
            "Near_Failure",
            "Degradation",
            "Degradation",
            "Early_Life",
        ]

        np.testing.assert_array_equal(
            assign_degradation_stage(values),
            expected
        )

    def test_invalid_stage_input(self):

        with pytest.raises(ValueError):

            assign_degradation_stage([-1, 25])

    def test_stage_order_preserved(self):

        values = [150, 10, 75, 40]

        expected = [
            "Early_Life",
            "Critical",
            "Degradation",
            "Near_Failure",
        ]

        np.testing.assert_array_equal(
            assign_degradation_stage(values),
            expected
        )


# --------------------------------------------------
# Sample weight calculation tests
# --------------------------------------------------

class TestSampleWeights:

    def test_uniform_weights(self, sample_rul):

        weights = calculate_sample_weights(
            sample_rul,
            "W0"
        )

        np.testing.assert_array_equal(
            weights,
            np.ones(len(sample_rul))
        )

    @pytest.mark.parametrize(
        "name",
        list(WEIGHTING_CONFIGS)
    )
    def test_mean_normalization(self, sample_rul, name):

        weights = calculate_sample_weights(
            sample_rul,
            name
        )

        np.testing.assert_allclose(
            weights.mean(),
            1.0,
            rtol=1e-12,
            atol=1e-12
        )

    @pytest.mark.parametrize(
        "name",
        list(WEIGHTING_CONFIGS)
    )
    def test_total_weight(self, sample_rul, name):

        weights = calculate_sample_weights(
            sample_rul,
            name
        )

        np.testing.assert_allclose(
            weights.sum(),
            len(sample_rul),
            rtol=1e-12,
            atol=1e-12
        )

    @pytest.mark.parametrize(
        "name",
        list(WEIGHTING_CONFIGS)
    )
    def test_positive_finite_weights(self, sample_rul, name):

        weights = calculate_sample_weights(
            sample_rul,
            name
        )

        assert np.all(np.isfinite(weights))
        assert np.all(weights > 0)
        assert weights.shape == sample_rul.shape
        assert weights.dtype == np.float64

    @pytest.mark.parametrize(
        "name",
        list(WEIGHTING_CONFIGS)
    )
    def test_monotonic_weighting(self, sample_rul, name):

        weights = calculate_sample_weights(
            sample_rul,
            name
        )

        assert np.all(np.diff(weights) <= 0)

    @pytest.mark.parametrize(
        "name",
        list(WEIGHTING_CONFIGS)
    )
    def test_relative_weight_ratios(self, name):

        config = get_weighting_config(name)

        weights = calculate_sample_weights(
            [10, 40, 75, 150],
            config
        )

        actual = weights / weights[-1]

        expected = np.array([
            config.critical_weight,
            config.near_failure_weight,
            config.degradation_weight,
            config.healthy_weight,
        ]) / config.healthy_weight

        np.testing.assert_allclose(
            actual,
            expected
        )

    def test_unnormalized_weights(self, boundary_rul):

        config = WeightingConfig(
            name="Raw",
            critical_weight=6,
            near_failure_weight=4,
            degradation_weight=2,
            healthy_weight=1,
            normalize=False,
        )

        expected = [
            6, 6, 4, 4,
            2, 2, 1, 1
        ]

        np.testing.assert_array_equal(
            calculate_sample_weights(
                boundary_rul,
                config
            ),
            expected
        )

    @pytest.mark.parametrize(
        "values",
        [
            [0, 10, 25],
            [26, 40, 50],
            [51, 75, 100],
            [101, 150, 200],
        ]
    )
    def test_single_stage_normalization(self, values):

        weights = calculate_sample_weights(
            values,
            "W4"
        )

        np.testing.assert_allclose(
            weights,
            np.ones(len(values))
        )

    def test_single_observation(self):

        weights = calculate_sample_weights(
            [10],
            "W4"
        )

        np.testing.assert_array_equal(
            weights,
            [1.0]
        )

    def test_input_not_modified(self, sample_rul):

        original = sample_rul.copy()

        calculate_sample_weights(
            sample_rul,
            "W4"
        )

        np.testing.assert_array_equal(
            sample_rul,
            original
        )

    def test_unsorted_input(self):

        values = np.array([150, 10, 75, 40])

        weights = calculate_sample_weights(
            values,
            "W4"
        )

        expected = np.array([1, 6, 2, 4])

        expected = expected / expected.mean()

        np.testing.assert_allclose(
            weights,
            expected
        )

    def test_invalid_rul_rejected(self):

        with pytest.raises(ValueError):

            calculate_sample_weights(
                [-1, 50],
                "W2"
            )

    def test_unknown_configuration_rejected(self):

        with pytest.raises(ValueError):

            calculate_sample_weights(
                [10, 50],
                "W99"
            )

    def test_extreme_weight_normalization(self):

        config = WeightingConfig(
            name="Extreme",
            critical_weight=1e300,
            near_failure_weight=1e299,
            degradation_weight=1e298,
            healthy_weight=1e297,
        )

        weights = calculate_sample_weights(
            [10, 40, 75, 150],
            config
        )

        assert np.all(np.isfinite(weights))
        assert np.all(weights > 0)

        np.testing.assert_allclose(
            weights.mean(),
            1.0
        )

    def test_unrepresentable_weight_ratio_rejected(self):

        config = WeightingConfig(
            name="ExtremeRatio",
            critical_weight=1e300,
            near_failure_weight=1,
            degradation_weight=1,
            healthy_weight=1e-300,
        )

        with pytest.raises(ValueError):

            calculate_sample_weights(
                [10, 150],
                config
            )


# --------------------------------------------------
# Weight summary tests
# --------------------------------------------------

class TestWeightSummary:

    def test_summary_schema(self, sample_rul):

        summary = summarize_sample_weights(
            sample_rul,
            "W2"
        )

        expected = [
            "Weighting_Config",
            "Degradation_Stage",
            "Number_of_Samples",
            "Sample_Percentage",
            "Mean_Weight",
            "Total_Weight",
            "Weight_Percentage",
        ]

        assert list(summary.columns) == expected

        assert len(summary) == 4

    def test_summary_sample_counts(self, sample_rul):

        summary = summarize_sample_weights(
            sample_rul,
            "W0"
        )

        assert summary["Number_of_Samples"].sum() == len(
            sample_rul
        )

        np.testing.assert_array_equal(
            summary["Number_of_Samples"],
            [3, 3, 3, 3]
        )

    @pytest.mark.parametrize(
        "name",
        list(WEIGHTING_CONFIGS)
    )
    def test_summary_percentages(self, sample_rul, name):

        summary = summarize_sample_weights(
            sample_rul,
            name
        )

        np.testing.assert_allclose(
            summary["Sample_Percentage"].sum(),
            100.0
        )

        np.testing.assert_allclose(
            summary["Weight_Percentage"].sum(),
            100.0
        )

    def test_uniform_weight_distribution(self, sample_rul):

        summary = summarize_sample_weights(
            sample_rul,
            "W0"
        )

        np.testing.assert_allclose(
            summary["Sample_Percentage"],
            summary["Weight_Percentage"]
        )

    def test_critical_weight_increases(self, sample_rul):

        baseline = summarize_sample_weights(
            sample_rul,
            "W0"
        )

        weighted = summarize_sample_weights(
            sample_rul,
            "W4"
        )

        assert (
            weighted.loc[0, "Weight_Percentage"]
            > baseline.loc[0, "Weight_Percentage"]
        )

    def test_missing_degradation_stages(self):

        summary = summarize_sample_weights(
            [0, 10, 25],
            "W3"
        )

        assert len(summary) == 4

        assert summary.loc[0, "Number_of_Samples"] == 3

        assert (
            summary.loc[1:, "Number_of_Samples"] == 0
        ).all()

        assert (
            summary.loc[1:, "Total_Weight"] == 0
        ).all()

        assert (
            summary.loc[1:, "Mean_Weight"].isna()
        ).all()

        np.testing.assert_allclose(
            summary.loc[0, "Weight_Percentage"],
            100.0
        )

    def test_summary_matches_direct_weights(self, sample_rul):

        weights = calculate_sample_weights(
            sample_rul,
            "W3"
        )

        summary = summarize_sample_weights(
            sample_rul,
            "W3"
        )

        np.testing.assert_allclose(
            summary["Total_Weight"].sum(),
            weights.sum()
        )

    def test_unnormalized_summary(self):

        config = WeightingConfig(
            name="Raw",
            critical_weight=4,
            near_failure_weight=3,
            degradation_weight=2,
            healthy_weight=1,
            normalize=False,
        )

        summary = summarize_sample_weights(
            [10, 40, 75, 150],
            config
        )

        np.testing.assert_allclose(
            summary["Total_Weight"],
            [4, 3, 2, 1]
        )

        np.testing.assert_allclose(
            summary["Weight_Percentage"],
            [40, 30, 20, 10]
        )


# --------------------------------------------------
# Effective sample size tests
# --------------------------------------------------

class TestEffectiveSampleSize:

    def test_uniform_effective_size(self):

        weights = np.ones(100)

        assert calculate_effective_sample_size(
            weights
        ) == pytest.approx(100)

    def test_known_effective_size(self):

        weights = np.array([1, 2, 3])

        expected = 36 / 14

        assert calculate_effective_sample_size(
            weights
        ) == pytest.approx(expected)

    def test_scale_invariance(self):

        weights = np.array([1, 2, 3, 4])

        original = calculate_effective_sample_size(
            weights
        )

        scaled = calculate_effective_sample_size(
            weights * 100
        )

        assert original == pytest.approx(scaled)

    def test_single_sample(self):

        assert calculate_effective_sample_size(
            [5]
        ) == pytest.approx(1)

    @pytest.mark.parametrize(
        "name",
        list(WEIGHTING_CONFIGS)
    )
    def test_effective_size_bounds(self, sample_rul, name):

        weights = calculate_sample_weights(
            sample_rul,
            name
        )

        effective_size = calculate_effective_sample_size(
            weights
        )

        assert effective_size >= 1 - 1e-12

        assert effective_size <= len(sample_rul) + 1e-12

    def test_aggressive_weighting_reduces_ess(self, sample_rul):

        uniform = calculate_sample_weights(
            sample_rul,
            "W0"
        )

        aggressive = calculate_sample_weights(
            sample_rul,
            "W4"
        )

        assert (
            calculate_effective_sample_size(aggressive)
            < calculate_effective_sample_size(uniform)
        )

    @pytest.mark.parametrize(
        "weights",
        [
            [],
            [0, 1],
            [-1, 1],
            [np.nan, 1],
            [np.inf, 1],
            [-np.inf, 1],
            [[1, 2], [3, 4]],
            1,
        ]
    )
    def test_invalid_weights(self, weights):

        with pytest.raises(ValueError):

            calculate_effective_sample_size(weights)

    def test_extreme_weights(self):

        weights = np.array([
            1e300,
            2e300,
            3e300,
        ])

        result = calculate_effective_sample_size(
            weights
        )

        assert np.isfinite(result)

        assert result == pytest.approx(36 / 14)


# --------------------------------------------------
# FD001 distribution regression tests
# --------------------------------------------------

class TestFD001Distribution:

    @pytest.fixture
    def development_distribution(self):

        return np.repeat(
            [10, 40, 75, 150],
            [2080, 2000, 4000, 8481]
        )

    def test_development_observation_count(
        self,
        development_distribution
    ):

        assert len(development_distribution) == 16561

    @pytest.mark.parametrize(
        "name,expected_ess",
        [
            ("W0", 16561.00),
            ("W1", 15247.18),
            ("W2", 13826.11),
            ("W3", 12522.30),
            ("W4", 10399.70),
        ]
    )
    def test_expected_effective_sample_size(
        self,
        development_distribution,
        name,
        expected_ess
    ):

        weights = calculate_sample_weights(
            development_distribution,
            name
        )

        actual = calculate_effective_sample_size(
            weights
        )

        assert actual == pytest.approx(
            expected_ess,
            abs=0.01
        )

    def test_expected_critical_weight_share(
        self,
        development_distribution
    ):

        summary = summarize_sample_weights(
            development_distribution,
            "W4"
        )

        assert summary.loc[
            0, "Weight_Percentage"
        ] == pytest.approx(
            33.7653,
            abs=0.0001
        )
