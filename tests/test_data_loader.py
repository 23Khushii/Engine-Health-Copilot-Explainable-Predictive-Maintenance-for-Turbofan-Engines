
import pytest

from src.preprocessing.data_loader import (
    load_dataset,
    load_test_rul,
    DATA_DIR,
    COLUMNS
)


def test_invalid_subset():

    with pytest.raises(ValueError):
        load_dataset("INVALID", "train")


def test_invalid_split():

    with pytest.raises(ValueError):
        load_dataset("FD001", "invalid")


def test_column_schema():

    assert len(COLUMNS) == 26

    assert len(set(COLUMNS)) == 26

    assert COLUMNS[0] == "engine_id"

    assert COLUMNS[1] == "cycle"


@pytest.mark.skipif(
    not (DATA_DIR / "train_FD001.txt").exists(),
    reason="NASA training dataset not available"
)
def test_training_dataset():

    df = load_dataset("FD001", "train")

    assert df.shape == (20631, 26)

    assert df["engine_id"].nunique() == 100

    assert df.isnull().sum().sum() == 0

    assert not df.duplicated(
        ["engine_id", "cycle"]
    ).any()


@pytest.mark.skipif(
    not (DATA_DIR / "test_FD001.txt").exists(),
    reason="NASA test dataset not available"
)
def test_testing_dataset():

    df = load_dataset("FD001", "test")

    assert df.shape == (13096, 26)

    assert df["engine_id"].nunique() == 100


@pytest.mark.skipif(
    not (DATA_DIR / "RUL_FD001.txt").exists(),
    reason="NASA RUL labels not available"
)
def test_rul_labels():

    rul = load_test_rul("FD001")

    assert rul.shape == (100, 2)

    assert (rul["RUL"] >= 0).all()

    assert rul["engine_id"].is_unique
