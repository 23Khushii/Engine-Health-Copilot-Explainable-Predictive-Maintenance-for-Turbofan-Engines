
import pandas as pd

from src.preprocessing.data_loader import (
    load_dataset,
    SENSOR_COLUMNS
)


RUL_CAP = 125
WINDOW_SIZE = 10


def add_rul_labels(
    df: pd.DataFrame,
    rul_cap: int = RUL_CAP
) -> pd.DataFrame:
    """Generate RUL labels for complete training histories."""

    if rul_cap <= 0:
        raise ValueError("RUL cap must be positive")

    df = df.copy()

    max_cycles = df.groupby(
        "engine_id"
    )["cycle"].transform("max")

    df["RUL"] = max_cycles - df["cycle"]

    df["RUL_capped"] = df["RUL"].clip(
        upper=rul_cap
    )

    return df


def identify_constant_sensors(
    df: pd.DataFrame
) -> list[str]:
    """Identify sensors with no variation."""

    return [
        sensor
        for sensor in SENSOR_COLUMNS
        if df[sensor].nunique() <= 1
    ]


def add_rolling_features(
    df: pd.DataFrame,
    sensors: list[str],
    window_size: int = WINDOW_SIZE
) -> pd.DataFrame:
    """Generate causal rolling statistics per engine."""

    if window_size < 1:
        raise ValueError("Window size must be positive")

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True).copy()

    features = {}

    for sensor in sensors:

        grouped = df.groupby("engine_id")[sensor]

        features[f"{sensor}_rolling_mean"] = (
            grouped.transform(
                lambda x: x.rolling(
                    window=window_size,
                    min_periods=1
                ).mean()
            )
        )

        features[f"{sensor}_rolling_std"] = (
            grouped.transform(
                lambda x: x.rolling(
                    window=window_size,
                    min_periods=1
                ).std(ddof=0)
            )
        )

    return pd.concat(
        [df, pd.DataFrame(features, index=df.index)],
        axis=1
    )


def add_difference_features(
    df: pd.DataFrame,
    sensors: list[str]
) -> pd.DataFrame:
    """Calculate cycle-to-cycle sensor differences."""

    df = df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True).copy()

    features = {}

    for sensor in sensors:

        features[f"{sensor}_diff"] = (
            df.groupby("engine_id")[sensor]
            .diff()
            .fillna(0)
        )

    return pd.concat(
        [df, pd.DataFrame(features, index=df.index)],
        axis=1
    )


def engineer_features(
    df: pd.DataFrame,
    sensors: list[str],
    window_size: int = WINDOW_SIZE,
    rul_cap: int = RUL_CAP,
    include_rul: bool = False
) -> pd.DataFrame:
    """Execute the feature engineering workflow."""

    df = df.copy()

    if include_rul:
        df = add_rul_labels(df, rul_cap)

    df = add_rolling_features(
        df,
        sensors,
        window_size
    )

    df = add_difference_features(
        df,
        sensors
    )

    return df


if __name__ == "__main__":

    train_df = load_dataset("FD001", "train")

    constant_sensors = identify_constant_sensors(
        train_df
    )

    selected_sensors = [
        sensor
        for sensor in SENSOR_COLUMNS
        if sensor not in constant_sensors
    ]

    processed_df = engineer_features(
        train_df,
        sensors=selected_sensors,
        include_rul=True
    )

    print("Original shape:", train_df.shape)

    print("\nConstant sensors:", constant_sensors)
    print("Selected sensors:", selected_sensors)
    print("Number of selected sensors:", len(selected_sensors))

    print("\nProcessed shape:", processed_df.shape)

    print(
        "Missing values:",
        processed_df.isnull().sum().sum()
    )

    print("\nSample engineered features:")

    print(
        processed_df[
            [
                "engine_id",
                "cycle",
                "sensor_11",
                "sensor_11_rolling_mean",
                "sensor_11_rolling_std",
                "sensor_11_diff",
                "RUL",
                "RUL_capped"
            ]
        ].head(10).to_string(index=False)
    )

    print("\nFeature engineering completed successfully!")
