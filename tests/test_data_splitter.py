
import pytest

from src.preprocessing.data_splitter import (
    split_by_engine
)


def test_engine_separation(sample_data):

    train, val = split_by_engine(
        sample_data,
        validation_size=0.2
    )

    train_ids = set(train["engine_id"])
    val_ids = set(val["engine_id"])

    assert train_ids.isdisjoint(val_ids)


def test_engine_count(sample_data):

    train, val = split_by_engine(
        sample_data,
        validation_size=0.2
    )

    assert train["engine_id"].nunique() == 4

    assert val["engine_id"].nunique() == 1


def test_no_data_loss(sample_data):

    train, val = split_by_engine(sample_data)

    assert len(train) + len(val) == len(sample_data)

    all_ids = (
        set(train["engine_id"])
        | set(val["engine_id"])
    )

    assert all_ids == set(sample_data["engine_id"])


def test_reproducibility(sample_data):

    train_1, val_1 = split_by_engine(
        sample_data,
        random_state=42
    )

    train_2, val_2 = split_by_engine(
        sample_data,
        random_state=42
    )

    assert train_1.equals(train_2)

    assert val_1.equals(val_2)


def test_invalid_validation_size(sample_data):

    with pytest.raises(ValueError):

        split_by_engine(
            sample_data,
            validation_size=1.5
        )


def test_single_engine_error(sample_data):

    single_engine = sample_data[
        sample_data["engine_id"] == 1
    ]

    with pytest.raises(ValueError):

        split_by_engine(single_engine)
