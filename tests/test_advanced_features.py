
import numpy as np
import pandas as pd
import pytest

from src.preprocessing.advanced_features import (
    FeatureConfig,
    FEATURE_CONFIGS,
    get_feature_config,
    validate_feature_input,
    calculate_rolling_slope,
    generate_advanced_features
)

from src.preprocessing.feature_engineering import (
    engineer_features
)


# --------------------------------------------------
# Synthetic engine data
# --------------------------------------------------

@pytest.fixture
def engine_data():

    rows = []

    for engine_id in [1, 2, 3]:

        for cycle in range(1, 21):

            rows.append({
                "engine_id": engine_id,
                "cycle": cycle,
                "sensor_1": engine_id * 100 + 2 * cycle,
                "sensor_2": engine_id * 50 + cycle ** 2
            })

    return pd.DataFrame(rows)


@pytest.fixture
def sensors():

    return ["sensor_1", "sensor_2"]


# --------------------------------------------------
# Configuration tests
# --------------------------------------------------

def test_configuration_count():

    assert len(FEATURE_CONFIGS) == 9


def test_get_feature_config():

    config = get_feature_config("F7")

    assert isinstance(config, FeatureConfig)
    assert config.second_difference is True
    assert config.initial_deviation is True


def test_unknown_configuration():

    with pytest.raises(ValueError):

        get_feature_config("F99")


@pytest.mark.parametrize(
    "windows",
    [
        (0,),
        (1,),
        (-5,),
        (2.5,),
        (True,),
        (5, 5)
    ]
)
def test_invalid_windows(windows):

    with pytest.raises(ValueError):

        FeatureConfig(
            rolling_windows=windows
        )


def test_configuration_serialization():

    config = get_feature_config("F7")

    result = config.to_dict()

    assert result["name"] == "F7"

    assert result["rolling_windows"] == (
        5, 10, 20, 30
    )


# --------------------------------------------------
# Input validation tests
# --------------------------------------------------

def test_valid_input(engine_data, sensors):

    validate_feature_input(
        engine_data,
        sensors
    )


def test_empty_dataframe(engine_data, sensors):

    with pytest.raises(ValueError):

        validate_feature_input(
            engine_data.iloc[0:0],
            sensors
        )


def test_empty_sensor_list(engine_data):

    with pytest.raises(ValueError):

        validate_feature_input(
            engine_data,
            []
        )


def test_duplicate_sensors(engine_data):

    with pytest.raises(ValueError):

        validate_feature_input(
            engine_data,
            ["sensor_1", "sensor_1"]
        )


def test_invalid_sensor_column(engine_data):

    with pytest.raises(ValueError):

        validate_feature_input(
            engine_data,
            ["cycle"]
        )


def test_missing_sensor(engine_data):

    with pytest.raises(ValueError):

        validate_feature_input(
            engine_data,
            ["sensor_99"]
        )


def test_duplicate_observations(engine_data, sensors):

    duplicate = pd.concat(
        [
            engine_data,
            engine_data.iloc[[0]]
        ],
        ignore_index=True
    )

    with pytest.raises(ValueError):

        validate_feature_input(
            duplicate,
            sensors
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf]
)
def test_invalid_sensor_values(
    engine_data,
    sensors,
    invalid_value
):

    data = engine_data.astype({
        "sensor_1": float
    })

    data.loc[0, "sensor_1"] = invalid_value

    with pytest.raises(ValueError):

        validate_feature_input(
            data,
            sensors
        )


@pytest.mark.parametrize(
    "invalid_cycle",
    [0, -1, 1.5, np.inf, np.nan]
)
def test_invalid_cycles(
    engine_data,
    sensors,
    invalid_cycle
):

    data = engine_data.astype({
        "cycle": float
    })

    data.loc[0, "cycle"] = invalid_cycle

    with pytest.raises(ValueError):

        validate_feature_input(
            data,
            sensors
        )


def test_missing_engine_id(engine_data, sensors):

    data = engine_data.astype({
        "engine_id": float
    })

    data.loc[0, "engine_id"] = np.nan

    with pytest.raises(ValueError):

        validate_feature_input(
            data,
            sensors
        )


def test_incomplete_engine_history(
    engine_data,
    sensors
):

    data = engine_data.drop(index=5)

    with pytest.raises(ValueError):

        validate_feature_input(
            data,
            sensors
        )


# --------------------------------------------------
# Rolling slope tests
# --------------------------------------------------

def test_positive_linear_slope():

    values = np.array([
        10, 12, 14, 16, 18
    ])

    result = calculate_rolling_slope(
        values,
        window=3
    )

    np.testing.assert_allclose(
        result,
        [0, 2, 2, 2, 2]
    )


def test_negative_linear_slope():

    values = np.array([
        20, 17, 14, 11, 8
    ])

    result = calculate_rolling_slope(
        values,
        window=3
    )

    np.testing.assert_allclose(
        result,
        [0, -3, -3, -3, -3]
    )


def test_constant_slope():

    result = calculate_rolling_slope(
        [5, 5, 5, 5, 5],
        window=3
    )

    np.testing.assert_allclose(
        result,
        np.zeros(5)
    )


def test_single_observation_slope():

    result = calculate_rolling_slope(
        [100],
        window=10
    )

    np.testing.assert_allclose(
        result,
        [0]
    )


def test_large_offset_slope():

    values = (
        1e9 + 0.5 * np.arange(100)
    )

    result = calculate_rolling_slope(
        values,
        window=10
    )

    np.testing.assert_allclose(
        result[1:],
        0.5,
        atol=1e-8
    )


@pytest.mark.parametrize(
    "window",
    [0, 1, -5, 2.5, True]
)
def test_invalid_slope_window(window):

    with pytest.raises(ValueError):

        calculate_rolling_slope(
            [1, 2, 3],
            window
        )


@pytest.mark.parametrize(
    "values",
    [
        [],
        [[1, 2]],
        [1, np.nan],
        [1, np.inf]
    ]
)
def test_invalid_slope_values(values):

    with pytest.raises(ValueError):

        calculate_rolling_slope(
            values,
            window=3
        )


@pytest.mark.parametrize(
    "window",
    [2, 5, 10, 30]
)
def test_slope_against_reference(window):

    rng = np.random.default_rng(42)

    values = rng.normal(
        size=100
    ).cumsum()

    actual = calculate_rolling_slope(
        values,
        window
    )

    expected = []

    for end in range(len(values)):

        start = max(
            0,
            end - window + 1
        )

        segment = values[start:end + 1]

        if len(segment) < 2:

            expected.append(0.0)

        else:

            slope = np.polyfit(
                np.arange(len(segment)),
                segment,
                deg=1
            )[0]

            expected.append(slope)

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-8
    )


# --------------------------------------------------
# Feature count verification
# --------------------------------------------------

@pytest.mark.parametrize(
    "name,expected_count",
    [
        ("F0", 9),
        ("F1", 21),
        ("F2", 15),
        ("F3", 11),
        ("F4", 15),
        ("F5", 11),
        ("F6", 17),
        ("F7", 45),
        ("F8", 44)
    ]
)
def test_feature_counts(
    engine_data,
    sensors,
    name,
    expected_count
):

    result, features = generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config(name)
    )

    assert len(features) == expected_count

    assert len(features) == len(set(features))

    assert len(result) == len(engine_data)

    assert set(features).issubset(
        result.columns
    )


# --------------------------------------------------
# Backward compatibility
# --------------------------------------------------

def test_f0_matches_original_features(
    engine_data,
    sensors
):

    original = engineer_features(
        engine_data,
        sensors,
        window_size=10,
        include_rul=False
    )

    advanced, features = generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config("F0")
    )

    np.testing.assert_allclose(
        original[features].to_numpy(),
        advanced[features].to_numpy(),
        rtol=1e-8,
        atol=1e-8
    )


# --------------------------------------------------
# Individual feature correctness
# --------------------------------------------------

def test_rolling_mean(engine_data, sensors):

    result, _ = generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config("F1")
    )

    engine = result[
        result["engine_id"] == 1
    ]

    expected = (
        engine["sensor_1"]
        .rolling(5, min_periods=1)
        .mean()
    )

    np.testing.assert_allclose(
        engine["sensor_1_rolling_mean_w5"],
        expected
    )


def test_rolling_standard_deviation(
    engine_data,
    sensors
):

    result, _ = generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config("F1")
    )

    engine = result[
        result["engine_id"] == 1
    ]

    expected = (
        engine["sensor_1"]
        .rolling(5, min_periods=1)
        .std(ddof=0)
    )

    np.testing.assert_allclose(
        engine["sensor_1_rolling_std_w5"],
        expected
    )


def test_exponential_moving_average(
    engine_data,
    sensors
):

    result, _ = generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config("F2")
    )

    engine = result[
        result["engine_id"] == 1
    ]

    expected = (
        engine["sensor_1"]
        .ewm(span=5, adjust=False)
        .mean()
    )

    np.testing.assert_allclose(
        engine["sensor_1_ema_s5"],
        expected
    )


def test_first_difference(engine_data, sensors):

    result, _ = generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config("F0")
    )

    engine = result[
        result["engine_id"] == 1
    ]

    expected = np.concatenate(
        ([0], np.full(19, 2))
    )

    np.testing.assert_allclose(
        engine["sensor_1_diff"],
        expected
    )


def test_second_difference(engine_data, sensors):

    result, _ = generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config("F3")
    )

    engine = result[
        result["engine_id"] == 1
    ]

    expected = np.concatenate(
        ([0, 0], np.full(18, 2))
    )

    np.testing.assert_allclose(
        engine["sensor_2_diff2"],
        expected
    )


def test_initial_deviation(engine_data, sensors):

    result, _ = generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config("F5")
    )

    engine = result[
        result["engine_id"] == 1
    ]

    expected = 2 * np.arange(20)

    np.testing.assert_allclose(
        engine["sensor_1_initial_deviation"],
        expected
    )


def test_rolling_minimum_maximum(
    engine_data,
    sensors
):

    result, _ = generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config("F6")
    )

    engine = result[
        result["engine_id"] == 1
    ]

    expected_min = (
        engine["sensor_1"]
        .rolling(10, min_periods=1)
        .min()
    )

    expected_max = (
        engine["sensor_1"]
        .rolling(10, min_periods=1)
        .max()
    )

    np.testing.assert_allclose(
        engine["sensor_1_rolling_min_w10"],
        expected_min
    )

    np.testing.assert_allclose(
        engine["sensor_1_rolling_max_w10"],
        expected_max
    )


# --------------------------------------------------
# Future-data leakage verification
# --------------------------------------------------

@pytest.mark.parametrize(
    "name",
    list(FEATURE_CONFIGS)
)
def test_no_future_data_leakage(
    engine_data,
    sensors,
    name
):

    config = get_feature_config(name)

    full, features = generate_advanced_features(
        engine_data,
        sensors,
        config
    )

    truncated_data = engine_data[
        engine_data["cycle"] <= 10
    ].copy()

    truncated, truncated_features = (
        generate_advanced_features(
            truncated_data,
            sensors,
            config
        )
    )

    assert features == truncated_features

    full_prefix = full[
        full["cycle"] <= 10
    ]

    np.testing.assert_allclose(
        full_prefix[features].to_numpy(),
        truncated[features].to_numpy(),
        rtol=1e-8,
        atol=1e-8
    )


# --------------------------------------------------
# Engine isolation
# --------------------------------------------------

@pytest.mark.parametrize(
    "name",
    list(FEATURE_CONFIGS)
)
def test_engine_isolation(
    engine_data,
    sensors,
    name
):

    config = get_feature_config(name)

    combined, features = generate_advanced_features(
        engine_data,
        sensors,
        config
    )

    individual_data = engine_data[
        engine_data["engine_id"] == 2
    ]

    individual, individual_features = (
        generate_advanced_features(
            individual_data,
            sensors,
            config
        )
    )

    assert features == individual_features

    combined_engine = combined[
        combined["engine_id"] == 2
    ]

    np.testing.assert_allclose(
        combined_engine[features].to_numpy(),
        individual[features].to_numpy(),
        rtol=1e-8,
        atol=1e-8
    )


# --------------------------------------------------
# Additional safeguards
# --------------------------------------------------

def test_no_target_columns(engine_data, sensors):

    data = engine_data.copy()

    data["RUL"] = 20 - data["cycle"]

    data["RUL_capped"] = data["RUL"]

    _, features = generate_advanced_features(
        data,
        sensors,
        get_feature_config("F7")
    )

    forbidden = {
        "engine_id",
        "RUL",
        "RUL_capped"
    }

    assert not forbidden.intersection(features)


def test_engine_age_ablation(engine_data, sensors):

    _, features_f7 = generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config("F7")
    )

    _, features_f8 = generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config("F8")
    )

    assert "cycle" in features_f7

    assert "cycle" not in features_f8

    assert set(features_f7) - {"cycle"} == (
        set(features_f8)
    )


def test_finite_features(engine_data, sensors):

    result, features = generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config("F7")
    )

    assert np.isfinite(
        result[features].to_numpy()
    ).all()


def test_input_not_modified(engine_data, sensors):

    original = engine_data.copy(deep=True)

    generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config("F7")
    )

    pd.testing.assert_frame_equal(
        engine_data,
        original
    )


def test_unsorted_input(engine_data, sensors):

    shuffled = engine_data.sample(
        frac=1,
        random_state=42
    )

    expected, features = generate_advanced_features(
        engine_data,
        sensors,
        get_feature_config("F7")
    )

    actual, _ = generate_advanced_features(
        shuffled,
        sensors,
        get_feature_config("F7")
    )

    pd.testing.assert_frame_equal(
        actual,
        expected
    )


def test_existing_feature_collision(
    engine_data,
    sensors
):

    data = engine_data.copy()

    data["sensor_1_rolling_mean"] = 0

    with pytest.raises(ValueError):

        generate_advanced_features(
            data,
            sensors,
            get_feature_config("F0")
        )


def test_invalid_config_type(engine_data, sensors):

    with pytest.raises(TypeError):

        generate_advanced_features(
            engine_data,
            sensors,
            "F0"
        )
