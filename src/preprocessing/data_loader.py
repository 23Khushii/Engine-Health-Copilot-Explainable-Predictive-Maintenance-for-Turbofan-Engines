
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw"

COLUMNS = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)

SENSOR_COLUMNS = [
    f"sensor_{i}" for i in range(1, 22)
]

VALID_SUBSETS = {"FD001", "FD002", "FD003", "FD004"}


def load_dataset(
    subset: str = "FD001",
    split: str = "train"
) -> pd.DataFrame:
    """Load and validate a NASA C-MAPSS dataset."""

    if subset not in VALID_SUBSETS:
        raise ValueError(f"Invalid subset: {subset}")

    if split not in {"train", "test"}:
        raise ValueError("Split must be train or test")

    file_path = DATA_DIR / f"{split}_{subset}.txt"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None
    )

    if df.shape[1] != len(COLUMNS):
        raise ValueError("Unexpected number of columns")

    df.columns = COLUMNS

    if df.isnull().any().any():
        raise ValueError("Dataset contains missing values")

    if df.duplicated(["engine_id", "cycle"]).any():
        raise ValueError("Duplicate engine-cycle records")

    return df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)


def load_test_rul(
    subset: str = "FD001"
) -> pd.DataFrame:
    """Load actual RUL labels for test engines."""

    if subset not in VALID_SUBSETS:
        raise ValueError(f"Invalid subset: {subset}")

    file_path = DATA_DIR / f"RUL_{subset}.txt"

    if not file_path.exists():
        raise FileNotFoundError(
            f"RUL file not found: {file_path}"
        )

    rul = pd.read_csv(
        file_path,
        sep=r"\s+",
        header=None,
        names=["RUL"]
    )

    if rul["RUL"].isna().any() or (rul["RUL"] < 0).any():
        raise ValueError("Invalid RUL labels")

    rul.insert(0, "engine_id", range(1, len(rul) + 1))

    return rul


if __name__ == "__main__":

    train_df = load_dataset("FD001", "train")
    test_df = load_dataset("FD001", "test")
    test_rul = load_test_rul("FD001")

    print("Training shape:", train_df.shape)
    print("Testing shape:", test_df.shape)
    print("Test RUL shape:", test_rul.shape)

    print("Training engines:", train_df["engine_id"].nunique())
    print("Testing engines:", test_df["engine_id"].nunique())

    assert set(test_df["engine_id"]) == set(test_rul["engine_id"])

    print("\nDataset loading completed successfully!")
