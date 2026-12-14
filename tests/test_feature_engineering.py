
import numpy as np
import pandas as pd

from src.preprocessing.feature_engineering import (
    add_rul_labels,
    identify_constant_sensors,
    add_rolling_features,
    add_difference_features,
    engineer_features
)


def test_rul_calculation(sample_data):

    df = add_rul_labels(sample_data)

    first_engine = df[
        df["engine_id"] == 1
    ]

    assert first_engine["RUL"].iloc[0] == 9

    assert first_engine["RUL"].iloc[-1] == 0

    assert (df["RUL"] >= 0).all()


def test_rul_cap(sample_data):

    df = add_rul_labels(
        sample_data,
        rul_cap=5
    )

    assert df["RUL_capped"].max() == 5

    assert (
        df["RUL_capped"] <= df["RUL"]
    ).all()


def test_constant_sensor_detection(sample_data):

    constant_sensors = identify_constant_sensors(
        sample_data
    )

    assert constant_sensors == ["sensor_1"]


def test_rolling_mean(sample_data):

    df = add_rolling_features(
        sample_data,
        sensors=["sensor_2"],
        window_size=3
    )

    engine = df[df["engine_id"] == 1]

    expected = engine["sensor_2"].iloc[:3].mean()

    actual = engine[
        "sensor_2_rolling_mean"
    ].iloc[2]

    assert np.isclose(actual, expected)


def test_rolling_engine_isolation(sample_data):

    df = add_rolling_features(
        sample_data,
        sensors=["sensor_2"],
        window_size=3
    )

    first_cycles = df.groupby(
        "engine_id"
    ).head(1)

    assert np.allclose(
        first_cycles["sensor_2"],
        first_cycles["sensor_2_rolling_mean"]
    )

    assert np.allclose(
        first_cycles["sensor_2_rolling_std"],
        0
    )


def test_difference_features(sample_data):

    df = add_difference_features(
        sample_data,
        sensors=["sensor_2"]
    )

    first_cycles = df.groupby(
        "engine_id"
    ).head(1)

    assert (
        first_cycles["sensor_2_diff"] == 0
    ).all()

    remaining = df[df["cycle"] > 1]

    assert np.allclose(
        remaining["sensor_2_diff"],
        0.5
    )


def test_no_future_data_leakage(sample_data):

    full = add_rolling_features(
        sample_data,
        sensors=["sensor_2"],
        window_size=3
    )

    partial = sample_data[
        sample_data["cycle"] <= 5
    ]

    partial = add_rolling_features(
        partial,
        sensors=["sensor_2"],
        window_size=3
    )

    expected = full[
        full["cycle"] <= 5
    ].reset_index(drop=True)

    pd.testing.assert_series_equal(
        expected["sensor_2_rolling_mean"],
        partial["sensor_2_rolling_mean"]
    )

    pd.testing.assert_series_equal(
        expected["sensor_2_rolling_std"],
        partial["sensor_2_rolling_std"]
    )


def test_complete_feature_engineering(sample_data):

    df = engineer_features(
        sample_data,
        sensors=["sensor_2", "sensor_3"],
        include_rul=True
    )

    assert len(df) == len(sample_data)

    assert df.shape[1] == 34

    assert df.isnull().sum().sum() == 0


def test_inference_has_no_rul_labels(sample_data):

    df = engineer_features(
        sample_data,
        sensors=["sensor_2"],
        include_rul=False
    )

    assert "RUL" not in df.columns

    assert "RUL_capped" not in df.columns
