
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


# --------------------------------------------------
# Feature configuration
# --------------------------------------------------

@dataclass(frozen=True)
class FeatureConfig:

    name: str = "F0"

    rolling_windows: tuple = (10,)

    ema_spans: tuple = ()

    slope_windows: tuple = ()

    min_max_windows: tuple = ()

    first_difference: bool = True

    second_difference: bool = False

    initial_deviation: bool = False

    include_engine_age: bool = True

    def __post_init__(self):

        for values in (
            self.rolling_windows,
            self.ema_spans,
            self.slope_windows,
            self.min_max_windows
        ):

            if any(
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 2
                for value in values
            ):

                raise ValueError(
                    "Window sizes must be integers >= 2"
                )

            if len(values) != len(set(values)):

                raise ValueError(
                    "Duplicate window sizes"
                )

    def to_dict(self):

        return asdict(self)


# --------------------------------------------------
# Experimental feature configurations
# --------------------------------------------------

FEATURE_CONFIGS = {

    "F0": FeatureConfig(
        name="F0"
    ),

    "F1": FeatureConfig(
        name="F1",
        rolling_windows=(5, 10, 20, 30)
    ),

    "F2": FeatureConfig(
        name="F2",
        ema_spans=(5, 10, 20)
    ),

    "F3": FeatureConfig(
        name="F3",
        second_difference=True
    ),

    "F4": FeatureConfig(
        name="F4",
        slope_windows=(5, 10, 20)
    ),

    "F5": FeatureConfig(
        name="F5",
        initial_deviation=True
    ),

    "F6": FeatureConfig(
        name="F6",
        min_max_windows=(10, 20)
    ),

    "F7": FeatureConfig(
        name="F7",
        rolling_windows=(5, 10, 20, 30),
        ema_spans=(5, 10, 20),
        slope_windows=(5, 10, 20),
        min_max_windows=(10, 20),
        second_difference=True,
        initial_deviation=True
    ),

    "F8": FeatureConfig(
        name="F8",
        rolling_windows=(5, 10, 20, 30),
        ema_spans=(5, 10, 20),
        slope_windows=(5, 10, 20),
        min_max_windows=(10, 20),
        second_difference=True,
        initial_deviation=True,
        include_engine_age=False
    )
}


def get_feature_config(name):

    if name not in FEATURE_CONFIGS:

        raise ValueError(
            f"Unknown feature configuration: {name}"
        )

    return FEATURE_CONFIGS[name]


# --------------------------------------------------
# Input validation
# --------------------------------------------------

def validate_feature_input(df, sensors):

    if df.empty:

        raise ValueError("Input dataframe is empty")

    if not sensors:

        raise ValueError("No sensors selected")

    if len(sensors) != len(set(sensors)):

        raise ValueError("Duplicate sensors")

    if any(
        not sensor.startswith("sensor_")
        for sensor in sensors
    ):

        raise ValueError(
            "Only sensor columns are permitted"
        )

    required = {
        "engine_id",
        "cycle",
        *sensors
    }

    missing = required.difference(df.columns)

    if missing:

        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if df[["engine_id", "cycle"]].isna().any().any():

        raise ValueError(
            "Missing engine IDs or cycles"
        )

    if df.duplicated(
        ["engine_id", "cycle"]
    ).any():

        raise ValueError(
            "Duplicate engine-cycle observations"
        )

    cycles = df["cycle"].to_numpy(dtype=float)

    if (
        not np.isfinite(cycles).all()
        or (cycles < 1).any()
        or (cycles != np.floor(cycles)).any()
    ):

        raise ValueError("Invalid cycle values")

    values = df[sensors].to_numpy(dtype=float)

    if not np.isfinite(values).all():

        raise ValueError(
            "Non-finite sensor observations"
        )

    # Require complete histories starting at cycle 1.
    # Initial-deviation features need the actual
    # initial sensor observations.

    for _, group in df.groupby("engine_id"):

        observed = np.sort(
            group["cycle"].to_numpy()
        )

        expected = np.arange(
            1,
            len(group) + 1
        )

        if not np.array_equal(observed, expected):

            raise ValueError(
                "Incomplete engine history"
            )


# --------------------------------------------------
# Causal rolling slope
# --------------------------------------------------

def calculate_rolling_slope(values, window):

    if (
        not isinstance(window, int)
        or isinstance(window, bool)
        or window < 2
    ):

        raise ValueError("Invalid slope window")

    y = np.asarray(values, dtype=float)

    if y.ndim != 1 or y.size == 0:

        raise ValueError(
            "Expected a nonempty 1D array"
        )

    if not np.isfinite(y).all():

        raise ValueError(
            "Invalid slope observations"
        )

    length = len(y)

    positions = np.arange(
        length,
        dtype=float
    )

    # Center values around the first observation
    # to reduce numerical cancellation.

    centered = y - y[0]

    prefix_y = np.concatenate(
        ([0.0], np.cumsum(centered))
    )

    prefix_xy = np.concatenate(
        (
            [0.0],
            np.cumsum(positions * centered)
        )
    )

    end = np.arange(1, length + 1)

    start = np.maximum(
        end - window,
        0
    )

    count = (end - start).astype(float)

    sum_y = (
        prefix_y[end]
        - prefix_y[start]
    )

    sum_xy = (
        prefix_xy[end]
        - prefix_xy[start]
        - start * sum_y
    )

    sum_x = (
        count * (count - 1) / 2
    )

    sum_x_squared = (
        count
        * (count - 1)
        * (2 * count - 1)
        / 6
    )

    numerator = (
        count * sum_xy
        - sum_x * sum_y
    )

    denominator = (
        count * sum_x_squared
        - sum_x ** 2
    )

    slopes = np.zeros(
        length,
        dtype=float
    )

    np.divide(
        numerator,
        denominator,
        out=slopes,
        where=denominator > 0
    )

    return slopes


# --------------------------------------------------
# Advanced feature generation
# --------------------------------------------------

def generate_advanced_features(
    df,
    sensors,
    config
):

    sensors = list(sensors)

    validate_feature_input(
        df,
        sensors
    )

    if not isinstance(config, FeatureConfig):

        raise TypeError(
            "Expected a FeatureConfig instance"
        )

    result = (
        df.copy()
        .sort_values(["engine_id", "cycle"])
        .reset_index(drop=True)
    )

    grouped = result.groupby(
        "engine_id",
        sort=False
    )

    new_features = {}

    for sensor in sensors:

        sensor_group = grouped[sensor]

        # ------------------------------------------
        # Rolling statistics
        # ------------------------------------------

        for window in config.rolling_windows:

            mean_name = (
                f"{sensor}_rolling_mean"
                if window == 10
                else f"{sensor}_rolling_mean_w{window}"
            )

            std_name = (
                f"{sensor}_rolling_std"
                if window == 10
                else f"{sensor}_rolling_std_w{window}"
            )

            new_features[mean_name] = (
                sensor_group.transform(
                    lambda series: series.rolling(
                        window=window,
                        min_periods=1
                    ).mean()
                )
            )

            new_features[std_name] = (
                sensor_group.transform(
                    lambda series: series.rolling(
                        window=window,
                        min_periods=1
                    ).std(ddof=0)
                )
            )

        # ------------------------------------------
        # Exponential moving averages
        # ------------------------------------------

        for span in config.ema_spans:

            new_features[
                f"{sensor}_ema_s{span}"
            ] = sensor_group.transform(

                lambda series: series.ewm(
                    span=span,
                    adjust=False,
                    min_periods=1
                ).mean()
            )

        # ------------------------------------------
        # First-order differences
        # ------------------------------------------

        if config.first_difference:

            new_features[
                f"{sensor}_diff"
            ] = sensor_group.diff().fillna(0)

        # ------------------------------------------
        # Second-order differences
        # ------------------------------------------

        if config.second_difference:

            new_features[
                f"{sensor}_diff2"
            ] = sensor_group.transform(

                lambda series: (
                    series.diff()
                    .diff()
                    .fillna(0)
                )
            )

        # ------------------------------------------
        # Rolling degradation slopes
        # ------------------------------------------

        for window in config.slope_windows:

            new_features[
                f"{sensor}_slope_w{window}"
            ] = sensor_group.transform(

                lambda series: calculate_rolling_slope(
                    series.to_numpy(),
                    window
                )
            )

        # ------------------------------------------
        # Deviation from initial condition
        # ------------------------------------------

        if config.initial_deviation:

            initial = sensor_group.transform(
                "first"
            )

            new_features[
                f"{sensor}_initial_deviation"
            ] = result[sensor] - initial

        # ------------------------------------------
        # Rolling minimum and maximum
        # ------------------------------------------

        for window in config.min_max_windows:

            new_features[
                f"{sensor}_rolling_min_w{window}"
            ] = sensor_group.transform(

                lambda series: series.rolling(
                    window=window,
                    min_periods=1
                ).min()
            )

            new_features[
                f"{sensor}_rolling_max_w{window}"
            ] = sensor_group.transform(

                lambda series: series.rolling(
                    window=window,
                    min_periods=1
                ).max()
            )

    generated_df = pd.DataFrame(
        new_features,
        index=result.index
    )

    overlapping = set(
        generated_df.columns
    ).intersection(result.columns)

    if overlapping:

        raise ValueError(
            f"Existing feature columns: {sorted(overlapping)}"
        )

    result = pd.concat(
        [result, generated_df],
        axis=1
    )

    model_features = []

    if config.include_engine_age:

        model_features.append("cycle")

    model_features.extend(sensors)

    model_features.extend(
        generated_df.columns.tolist()
    )

    if not np.isfinite(
        result[model_features].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Generated non-finite features"
        )

    return result, model_features


# --------------------------------------------------
# Feature configuration summary
# --------------------------------------------------

def print_feature_configurations(
    number_of_sensors=15
):

    print("\n--- Advanced Feature Configurations ---")

    for name, config in FEATURE_CONFIGS.items():

        features_per_sensor = (
            1
            + 2 * len(config.rolling_windows)
            + len(config.ema_spans)
            + len(config.slope_windows)
            + 2 * len(config.min_max_windows)
            + int(config.first_difference)
            + int(config.second_difference)
            + int(config.initial_deviation)
        )

        total_features = (
            number_of_sensors
            * features_per_sensor
            + int(config.include_engine_age)
        )

        print(
            f"{name}: "
            f"{total_features} model features"
        )


if __name__ == "__main__":

    print_feature_configurations()
