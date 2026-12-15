
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

RANDOM_STATE = 42


def create_validation_benchmark(
    validation_df: pd.DataFrame,
    min_observed_cycles: int = 30,
    random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """Select one reproducible observation per engine."""

    if min_observed_cycles < 1:
        raise ValueError(
            "Minimum observed cycles must be positive"
        )

    required_columns = {
        "engine_id", "cycle", "RUL"
    }

    if not required_columns.issubset(
        validation_df.columns
    ):
        raise ValueError(
            "Required validation columns are missing"
        )

    if validation_df.empty:
        raise ValueError("Validation dataset is empty")

    rng = np.random.default_rng(random_state)

    selected_rows = []

    for engine_id, engine_df in validation_df.groupby(
        "engine_id", sort=True
    ):

        engine_df = engine_df.sort_values("cycle")

        # Exclude the actual failure cycle.
        candidates = engine_df[
            (engine_df["cycle"] >= min_observed_cycles)
            & (engine_df["RUL"] > 0)
        ]

        if candidates.empty:
            raise ValueError(
                f"No eligible observation for engine "
                f"{engine_id}"
            )

        selected_index = rng.integers(
            0, len(candidates)
        )

        selected_rows.append(
            candidates.iloc[[selected_index]]
        )

    benchmark = pd.concat(
        selected_rows,
        ignore_index=True
    )

    benchmark = benchmark.sort_values(
        "engine_id"
    ).reset_index(drop=True)

    if not benchmark["engine_id"].is_unique:
        raise ValueError(
            "Benchmark contains duplicate engine IDs"
        )

    return benchmark


def run_validation_benchmark(
    subset: str = "FD001"
):

    dataset_dir = PROCESSED_DIR / subset

    validation_df = pd.read_csv(
        dataset_dir / "validation.csv"
    )

    benchmark = create_validation_benchmark(
        validation_df
    )

    output_path = (
        dataset_dir / "validation_benchmark.csv"
    )

    benchmark.to_csv(
        output_path,
        index=False
    )

    print("\n--- Validation Benchmark ---")

    print(
        "Validation engines:",
        validation_df["engine_id"].nunique()
    )

    print(
        "Benchmark engines:",
        benchmark["engine_id"].nunique()
    )

    print("Benchmark shape:", benchmark.shape)

    print("\nSelected observation points:")

    print(
        benchmark[
            ["engine_id", "cycle", "RUL", "RUL_capped"]
        ].to_string(index=False)
    )

    print("\nActual RUL distribution:")

    print(benchmark["RUL"].describe())

    print("\nBenchmark saved to:")
    print(output_path)

    print(
        "\nValidation benchmark created successfully!"
    )


if __name__ == "__main__":
    run_validation_benchmark("FD001")
