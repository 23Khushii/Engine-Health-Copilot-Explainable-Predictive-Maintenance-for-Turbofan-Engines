
import numpy as np
import pandas as pd
import pytest

from src.evaluation.cross_validation import (
    create_engine_folds,
    validate_engine_folds,
    get_fold_data,
    create_evaluation_points,
    assign_rul_range
)


@pytest.fixture
def cv_dataset():

    records = []

    for engine_id in range(1, 11):

        lifetime = 100 + engine_id * 10

        for cycle in range(1, lifetime + 1):

            records.append({
                "engine_id": engine_id,
                "cycle": cycle,
                "sensor_1": float(cycle)
            })

    return pd.DataFrame(records)


def test_number_of_folds(cv_dataset):

    folds = create_engine_folds(
        cv_dataset,
        n_splits=5
    )

    assert len(folds) == 5


def test_no_engine_leakage(cv_dataset):

    folds = create_engine_folds(cv_dataset)

    for fold in folds:

        train_ids = set(
            fold["train_engines"]
        )

        eval_ids = set(
            fold["eval_engines"]
        )

        assert train_ids.isdisjoint(
            eval_ids
        )


def test_complete_engine_coverage(cv_dataset):

    folds = create_engine_folds(cv_dataset)

    evaluation_ids = [
        engine_id
        for fold in folds
        for engine_id in fold["eval_engines"]
    ]

    assert len(evaluation_ids) == 10

    assert len(set(evaluation_ids)) == 10

    assert set(evaluation_ids) == set(
        cv_dataset["engine_id"]
    )


def test_fold_reproducibility(cv_dataset):

    folds_a = create_engine_folds(
        cv_dataset,
        random_state=42
    )

    folds_b = create_engine_folds(
        cv_dataset,
        random_state=42
    )

    assert folds_a == folds_b


def test_invalid_number_of_folds(cv_dataset):

    with pytest.raises(ValueError):

        create_engine_folds(
            cv_dataset,
            n_splits=11
        )


def test_duplicate_observations(cv_dataset):

    invalid_df = pd.concat(
        [
            cv_dataset,
            cv_dataset.iloc[[0]]
        ],
        ignore_index=True
    )

    with pytest.raises(ValueError):

        create_engine_folds(invalid_df)


def test_detect_invalid_fold():

    invalid_folds = [{
        "fold_id": 1,
        "train_engines": [1, 2],
        "eval_engines": [2, 3]
    }]

    with pytest.raises(ValueError):

        validate_engine_folds(
            invalid_folds,
            [1, 2, 3]
        )


def test_get_fold_data(cv_dataset):

    folds = create_engine_folds(cv_dataset)

    train_df, eval_df = get_fold_data(
        cv_dataset,
        folds[0]
    )

    assert train_df["engine_id"].nunique() == 8

    assert eval_df["engine_id"].nunique() == 2

    assert len(train_df) + len(eval_df) == len(
        cv_dataset
    )


def test_evaluation_point_generation(cv_dataset):

    points = create_evaluation_points(
        cv_dataset
    )

    assert len(points) == 50

    assert points["engine_id"].nunique() == 10

    assert not points.duplicated(
        ["engine_id", "cycle"]
    ).any()


def test_minimum_observed_cycles(cv_dataset):

    points = create_evaluation_points(
        cv_dataset,
        min_observed_cycles=30
    )

    assert (points["cycle"] >= 30).all()


def test_correct_rul_labels(cv_dataset):

    points = create_evaluation_points(
        cv_dataset
    )

    lifetimes = (
        cv_dataset.groupby("engine_id")["cycle"]
        .max()
    )

    expected_rul = (
        points["engine_id"].map(lifetimes)
        - points["cycle"]
    )

    np.testing.assert_array_equal(
        points["RUL"],
        expected_rul
    )


def test_failure_cycle_excluded(cv_dataset):

    points = create_evaluation_points(
        cv_dataset
    )

    assert (points["RUL"] > 0).all()


def test_invalid_observation_fraction(cv_dataset):

    with pytest.raises(ValueError):

        create_evaluation_points(
            cv_dataset,
            fractions=[0.2, 1.5]
        )


def test_incomplete_engine_history(cv_dataset):

    invalid_df = cv_dataset.drop(
        index=cv_dataset.index[0]
    )

    with pytest.raises(ValueError):

        create_evaluation_points(
            invalid_df
        )


def test_duplicate_selected_cycles():

    df = pd.DataFrame({
        "engine_id": [1] * 40,
        "cycle": np.arange(1, 41)
    })

    points = create_evaluation_points(
        df,
        fractions=[0.1, 0.2, 0.3],
        min_observed_cycles=30
    )

    assert len(points) == 1

    assert points.iloc[0]["cycle"] == 30


@pytest.mark.parametrize(
    "rul,expected",
    [
        (6, "0-25"),
        (25, "0-25"),
        (26, "26-50"),
        (50, "26-50"),
        (51, "51-75"),
        (76, "76-100"),
        (101, "101-125"),
        (126, "126-150"),
        (151, "151+")
    ]
)
def test_rul_range_classification(
    rul,
    expected
):

    assert assign_rul_range(rul) == expected
