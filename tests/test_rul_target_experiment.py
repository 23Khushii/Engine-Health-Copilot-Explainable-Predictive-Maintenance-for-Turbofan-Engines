
import numpy as np
import pandas as pd
import pytest

from src.models.rul_target_experiment import (
    get_experiment_name,
    prepare_target,
    clip_predictions,
    create_inner_split,
    select_evaluation_rows
)


def test_experiment_names():

    assert get_experiment_name(125) == "Cap_125"

    assert get_experiment_name(None) == "Uncapped"


def test_capped_target():

    result = prepare_target(
        [0, 50, 125, 150, 200],
        125
    )

    np.testing.assert_array_equal(
        result,
        [0, 50, 125, 125, 125]
    )


def test_uncapped_target():

    result = prepare_target(
        [0, 50, 150, 200],
        None
    )

    np.testing.assert_array_equal(
        result,
        [0, 50, 150, 200]
    )


@pytest.mark.parametrize(
    "cap",
    [0, -10, np.nan, np.inf]
)
def test_invalid_cap(cap):

    with pytest.raises(ValueError):

        prepare_target(
            [10, 20],
            cap
        )


@pytest.mark.parametrize(
    "values",
    [
        [-1, 10],
        [np.nan, 10],
        [np.inf, 10],
        [],
        [[10, 20]]
    ]
)
def test_invalid_targets(values):

    with pytest.raises(ValueError):

        prepare_target(values, 125)


def test_capped_predictions():

    result = clip_predictions(
        [-5, 10, 150],
        125
    )

    np.testing.assert_array_equal(
        result,
        [0, 10, 125]
    )


def test_uncapped_predictions():

    result = clip_predictions(
        [-5, 10, 150],
        None
    )

    np.testing.assert_array_equal(
        result,
        [0, 10, 150]
    )


def test_invalid_predictions():

    with pytest.raises(ValueError):

        clip_predictions(
            [10, np.nan],
            125
        )


def test_inner_split():

    df = pd.DataFrame({
        "engine_id": np.repeat(
            np.arange(1, 11),
            10
        ),
        "cycle": np.tile(
            np.arange(1, 11),
            10
        )
    })

    fit_df, stopping_df = create_inner_split(df)

    assert fit_df["engine_id"].nunique() == 8

    assert stopping_df["engine_id"].nunique() == 2

    assert set(
        fit_df["engine_id"]
    ).isdisjoint(
        stopping_df["engine_id"]
    )

    assert len(fit_df) + len(stopping_df) == len(df)


def test_select_evaluation_rows():

    processed = pd.DataFrame({
        "engine_id": [1, 1, 2, 2],
        "cycle": [1, 2, 1, 2],
        "RUL": [9, 8, 19, 18],
        "sensor_1": [0.1, 0.2, 0.3, 0.4]
    })

    points = pd.DataFrame({
        "engine_id": [1, 2],
        "cycle": [2, 1],
        "RUL": [8, 19]
    })

    result = select_evaluation_rows(
        processed,
        points
    )

    assert len(result) == 2

    assert result["RUL"].tolist() == [8, 19]

    assert result["sensor_1"].tolist() == [
        0.2,
        0.3
    ]


def test_missing_evaluation_row():

    processed = pd.DataFrame({
        "engine_id": [1],
        "cycle": [1],
        "RUL": [9]
    })

    points = pd.DataFrame({
        "engine_id": [2],
        "cycle": [1],
        "RUL": [19]
    })

    with pytest.raises(ValueError):

        select_evaluation_rows(
            processed,
            points
        )


def test_mismatched_evaluation_target():

    processed = pd.DataFrame({
        "engine_id": [1],
        "cycle": [1],
        "RUL": [9]
    })

    points = pd.DataFrame({
        "engine_id": [1],
        "cycle": [1],
        "RUL": [99]
    })

    with pytest.raises(AssertionError):

        select_evaluation_rows(
            processed,
            points
        )
