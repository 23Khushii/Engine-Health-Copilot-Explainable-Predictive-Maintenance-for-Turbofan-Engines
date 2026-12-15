
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd


# --------------------------------------------------
# Weighting configuration
# --------------------------------------------------

@dataclass(frozen=True)
class WeightingConfig:

    name: str = "W0"

    critical_weight: float = 1.0
    near_failure_weight: float = 1.0
    degradation_weight: float = 1.0
    healthy_weight: float = 1.0

    normalize: bool = True

    def __post_init__(self):

        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Configuration name must be non-empty.")

        weights = [
            self.critical_weight,
            self.near_failure_weight,
            self.degradation_weight,
            self.healthy_weight,
        ]

        for weight in weights:

            if (
                isinstance(weight, (bool, np.bool_))
                or not isinstance(
                    weight,
                    (int, float, np.integer, np.floating)
                )
                or not np.isfinite(weight)
                or weight <= 0
            ):
                raise ValueError(
                    "All weights must be finite positive numbers."
                )

        if not (
            self.critical_weight
            >= self.near_failure_weight
            >= self.degradation_weight
            >= self.healthy_weight
        ):
            raise ValueError(
                "Weights must not increase as RUL increases."
            )

        if not isinstance(self.normalize, bool):
            raise ValueError("normalize must be a boolean.")

    def to_dict(self):

        return asdict(self)


# --------------------------------------------------
# Predefined weighting strategies
# --------------------------------------------------

WEIGHTING_CONFIGS = {

    "W0": WeightingConfig(
        name="W0",
        critical_weight=1.0,
        near_failure_weight=1.0,
        degradation_weight=1.0,
        healthy_weight=1.0,
    ),

    "W1": WeightingConfig(
        name="W1",
        critical_weight=2.0,
        near_failure_weight=1.5,
        degradation_weight=1.0,
        healthy_weight=1.0,
    ),

    "W2": WeightingConfig(
        name="W2",
        critical_weight=3.0,
        near_failure_weight=2.0,
        degradation_weight=1.5,
        healthy_weight=1.0,
    ),

    "W3": WeightingConfig(
        name="W3",
        critical_weight=4.0,
        near_failure_weight=3.0,
        degradation_weight=2.0,
        healthy_weight=1.0,
    ),

    "W4": WeightingConfig(
        name="W4",
        critical_weight=6.0,
        near_failure_weight=4.0,
        degradation_weight=2.0,
        healthy_weight=1.0,
    ),
}


# --------------------------------------------------
# Configuration retrieval
# --------------------------------------------------

def get_weighting_config(config="W0"):

    if isinstance(config, WeightingConfig):
        return config

    if not isinstance(config, str):
        raise TypeError(
            "Expected a configuration name or WeightingConfig."
        )

    if config not in WEIGHTING_CONFIGS:
        raise ValueError(
            f"Unknown weighting configuration: {config}. "
            f"Available: {list(WEIGHTING_CONFIGS)}"
        )

    return WEIGHTING_CONFIGS[config]


# --------------------------------------------------
# RUL validation
# --------------------------------------------------

def validate_rul_values(rul_values):

    try:
        values = np.asarray(rul_values)

        if values.dtype.kind not in "iuf":
            raise ValueError(
                "RUL values must contain real numbers."
            )

        values = values.astype(np.float64)

    except (TypeError, ValueError, OverflowError) as error:

        raise ValueError(
            "RUL values must be numeric."
        ) from error

    if values.ndim != 1:
        raise ValueError(
            "RUL values must be one-dimensional."
        )

    if values.size == 0:
        raise ValueError(
            "RUL values cannot be empty."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "RUL values must be finite."
        )

    if np.any(values < 0):
        raise ValueError(
            "RUL values cannot be negative."
        )

    return values


# --------------------------------------------------
# Degradation stage assignment
# --------------------------------------------------

def assign_degradation_stage(rul_values):

    rul = validate_rul_values(rul_values)

    stages = np.select(
        [
            rul <= 25,
            (rul > 25) & (rul <= 50),
            (rul > 50) & (rul <= 100),
        ],
        [
            "Critical",
            "Near_Failure",
            "Degradation",
        ],
        default="Early_Life",
    )

    return stages


# --------------------------------------------------
# Sample weight calculation
# --------------------------------------------------

def calculate_sample_weights(
    rul_values,
    config="W0"
):

    rul = validate_rul_values(rul_values)

    config = get_weighting_config(config)

    weights = np.select(
        [
            rul <= 25,
            (rul > 25) & (rul <= 50),
            (rul > 50) & (rul <= 100),
        ],
        [
            config.critical_weight,
            config.near_failure_weight,
            config.degradation_weight,
        ],
        default=config.healthy_weight,
    ).astype(np.float64)

    if config.normalize:

        # Scale before averaging to avoid overflow.
        scaled_weights = weights / np.max(weights)

        mean_weight = np.mean(scaled_weights)

        if (
            not np.isfinite(mean_weight)
            or mean_weight <= 0
        ):
            raise ValueError(
                "Invalid mean sample weight."
            )

        weights = scaled_weights / mean_weight

    if not np.all(np.isfinite(weights)):
        raise ValueError(
            "Generated weights contain non-finite values."
        )

    if np.any(weights <= 0):
        raise ValueError(
            "Generated weights must be positive."
        )

    if weights.shape != rul.shape:
        raise RuntimeError(
            "Sample weights do not match RUL dimensions."
        )

    return weights


# --------------------------------------------------
# Weight distribution analysis
# --------------------------------------------------

def summarize_sample_weights(
    rul_values,
    config="W0"
):

    rul = validate_rul_values(rul_values)

    config = get_weighting_config(config)

    weights = calculate_sample_weights(
        rul,
        config
    )

    stages = assign_degradation_stage(rul)

    stage_order = [
        "Critical",
        "Near_Failure",
        "Degradation",
        "Early_Life",
    ]

    total_weight = float(np.sum(weights))

    rows = []

    for stage in stage_order:

        mask = stages == stage

        stage_weights = weights[mask]

        count = int(np.sum(mask))

        weight_sum = float(np.sum(stage_weights))

        rows.append({
            "Weighting_Config": config.name,
            "Degradation_Stage": stage,
            "Number_of_Samples": count,
            "Sample_Percentage": (
                count / len(rul) * 100
            ),
            "Mean_Weight": (
                float(np.mean(stage_weights))
                if count > 0
                else np.nan
            ),
            "Total_Weight": weight_sum,
            "Weight_Percentage": (
                weight_sum / total_weight * 100
            ),
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# Effective sample size
# --------------------------------------------------

def calculate_effective_sample_size(weights):

    weights = np.asarray(weights, dtype=np.float64)

    if weights.ndim != 1 or weights.size == 0:
        raise ValueError(
            "Weights must be a non-empty 1D array."
        )

    if (
        not np.all(np.isfinite(weights))
        or np.any(weights <= 0)
    ):
        raise ValueError(
            "Weights must be finite and positive."
        )

    # ESS is invariant to uniform weight scaling.
    scaled = weights / np.max(weights)

    effective_size = (
        np.sum(scaled) ** 2
        / np.sum(scaled ** 2)
    )

    return float(effective_size)


# --------------------------------------------------
# Verification using actual FD001 training data
# --------------------------------------------------

def run_weighting_verification():

    from src.evaluation.cross_validation import (
        load_development_data,
    )

    from src.preprocessing.feature_engineering import (
        add_rul_labels,
    )

    development_df = load_development_data("FD001")

    development_df = add_rul_labels(
        development_df,
        rul_cap=175
    )

    rul = development_df["RUL"].to_numpy()

    print("\n--- Sample Weighting Verification ---")

    print(
        f"Development engines: "
        f"{development_df['engine_id'].nunique()}"
    )

    print(f"Training observations: {len(rul)}")

    print(f"Minimum RUL: {rul.min():.0f}")
    print(f"Maximum RUL: {rul.max():.0f}")

    all_summaries = []

    for name, config in WEIGHTING_CONFIGS.items():

        weights = calculate_sample_weights(
            rul,
            config
        )

        summary = summarize_sample_weights(
            rul,
            config
        )

        effective_size = calculate_effective_sample_size(
            weights
        )

        np.testing.assert_allclose(
            np.mean(weights),
            1.0,
            rtol=1e-12,
            atol=1e-12
        )

        np.testing.assert_allclose(
            summary["Weight_Percentage"].sum(),
            100.0,
            rtol=1e-12,
            atol=1e-12
        )

        if name == "W0":

            np.testing.assert_array_equal(
                weights,
                np.ones(len(rul))
            )

        print(f"\n--- {name} ---")

        print(f"Minimum weight: {weights.min():.6f}")
        print(f"Maximum weight: {weights.max():.6f}")
        print(f"Mean weight: {weights.mean():.6f}")
        print(f"Total weight: {weights.sum():.4f}")

        print(
            f"Effective sample size: "
            f"{effective_size:.2f}"
        )

        print(
            f"Effective sample size ratio: "
            f"{effective_size / len(rul) * 100:.2f}%"
        )

        print(
            summary.to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

        all_summaries.append(summary)

    print("\nAll weighting verification checks passed.")

    return pd.concat(
        all_summaries,
        ignore_index=True
    )


if __name__ == "__main__":

    run_weighting_verification()
