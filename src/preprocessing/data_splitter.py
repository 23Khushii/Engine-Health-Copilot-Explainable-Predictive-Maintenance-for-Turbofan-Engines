
import pandas as pd

from sklearn.model_selection import train_test_split

from src.preprocessing.data_loader import load_dataset


VALIDATION_SIZE = 0.20
RANDOM_STATE = 42


def split_by_engine(
    df: pd.DataFrame,
    validation_size: float = VALIDATION_SIZE,
    random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into training and validation sets by engine ID."""

    if not 0 < validation_size < 1:
        raise ValueError(
            "Validation size must be between 0 and 1"
        )

    if "engine_id" not in df.columns:
        raise ValueError("engine_id column is missing")

    if df["engine_id"].isna().any():
        raise ValueError("Missing engine IDs")

    engine_ids = sorted(df["engine_id"].unique())

    if len(engine_ids) < 2:
        raise ValueError("At least two engines are required")

    train_ids, val_ids = train_test_split(
        engine_ids,
        test_size=validation_size,
        random_state=random_state,
        shuffle=True
    )

    train_df = df[
        df["engine_id"].isin(train_ids)
    ].copy()

    val_df = df[
        df["engine_id"].isin(val_ids)
    ].copy()

    train_df = train_df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    val_df = val_df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    validate_split(df, train_df, val_df)

    return train_df, val_df


def validate_split(
    original_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame
) -> None:
    """Validate engine separation and data integrity."""

    train_ids = set(train_df["engine_id"])
    val_ids = set(val_df["engine_id"])
    original_ids = set(original_df["engine_id"])

    overlapping_ids = train_ids.intersection(val_ids)

    if overlapping_ids:
        raise ValueError(
            f"Data leakage detected: {overlapping_ids}"
        )

    if train_ids.union(val_ids) != original_ids:
        raise ValueError("Engine IDs were lost during splitting")

    if len(train_df) + len(val_df) != len(original_df):
        raise ValueError("Rows were lost during splitting")

    if train_df.empty or val_df.empty:
        raise ValueError("One of the partitions is empty")


def print_split_summary(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame
) -> None:
    """Display training and validation statistics."""

    train_engines = train_df["engine_id"].nunique()
    val_engines = val_df["engine_id"].nunique()

    total_rows = len(train_df) + len(val_df)

    print("\n--- Dataset Split Summary ---")

    print("\nTraining set:")
    print("Engines:", train_engines)
    print("Shape:", train_df.shape)
    print(
        f"Row percentage: "
        f"{len(train_df) / total_rows * 100:.2f}%"
    )

    print("\nValidation set:")
    print("Engines:", val_engines)
    print("Shape:", val_df.shape)
    print(
        f"Row percentage: "
        f"{len(val_df) / total_rows * 100:.2f}%"
    )

    overlap = set(train_df["engine_id"]).intersection(
        val_df["engine_id"]
    )

    print("\nOverlapping engine IDs:", len(overlap))
    print("Total observations:", total_rows)

    print("\nDataset splitting completed successfully!")


if __name__ == "__main__":

    df = load_dataset("FD001", "train")

    train_df, val_df = split_by_engine(df)

    print_split_summary(train_df, val_df)
