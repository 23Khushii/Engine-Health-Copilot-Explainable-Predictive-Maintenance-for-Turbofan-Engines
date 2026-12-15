
import json
import platform
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import xgboost

from src.preprocessing.data_loader import load_dataset

from src.models.final_xgboost import (
    load_final_config,
    verify_selection_source,
    select_final_tree_count,
    validate_full_training_data,
    prepare_final_training_data,
    train_final_model,
    calculate_dataframe_hash,
    resolve_project_path,
    save_json,
)

from src.models.xgboost_inference import (
    XGBoostInferenceEngine,
    DEFAULT_MODEL_DIR,
)

from src.models.rul_target_experiment import (
    clip_predictions,
)


# --------------------------------------------------
# Verification configuration
# --------------------------------------------------

WARMUP_RUNS = 5

BENCHMARK_RUNS = 30

RTOL = 1e-6

ATOL = 1e-6


# --------------------------------------------------
# Numerical comparison
# --------------------------------------------------

def compare_arrays(
    expected,
    actual,
    check_name,
):

    expected = np.asarray(
        expected,
        dtype=np.float64,
    )

    actual = np.asarray(
        actual,
        dtype=np.float64,
    )

    if expected.shape != actual.shape:
        raise RuntimeError(
            f"{check_name}: shape mismatch."
        )

    if expected.size == 0:
        raise ValueError(
            f"{check_name}: empty arrays."
        )

    if not np.isfinite(expected).all():
        raise RuntimeError(
            f"{check_name}: invalid expected values."
        )

    if not np.isfinite(actual).all():
        raise RuntimeError(
            f"{check_name}: invalid actual values."
        )

    np.testing.assert_allclose(
        actual,
        expected,
        rtol=RTOL,
        atol=ATOL,
        err_msg=check_name,
    )

    difference = np.abs(
        actual - expected
    )

    return {
        "check": check_name,
        "status": "PASSED",
        "number_of_values": int(expected.size),
        "maximum_absolute_difference": float(
            difference.max()
        ),
        "mean_absolute_difference": float(
            difference.mean()
        ),
        "exact_match": bool(
            np.array_equal(expected, actual)
        ),
        "rtol": RTOL,
        "atol": ATOL,
    }


# --------------------------------------------------
# Reproduce final training
# --------------------------------------------------

def verify_training_reproduction(
    engine,
    config,
    raw_df,
):

    print("\nReproducing final training...")

    actual_dataset_hash = (
        calculate_dataframe_hash(raw_df)
    )

    expected_dataset_hash = engine.metadata[
        "dataset_sha256"
    ]

    if actual_dataset_hash != expected_dataset_hash:
        raise RuntimeError(
            "Training dataset fingerprint mismatch."
        )

    selection = verify_selection_source(
        config
    )

    validate_full_training_data(
        raw_df,
        selection["development_engine_ids"],
    )

    number_of_trees, _, _ = (
        select_final_tree_count(
            config,
            selection["expected_fold_ids"],
        )
    )

    if number_of_trees != engine.metadata[
        "number_of_trees"
    ]:
        raise RuntimeError(
            "Final tree count mismatch."
        )

    (
        reference_pipeline,
        _,
        reference_features,
        targets,
    ) = prepare_final_training_data(
        raw_df,
        config,
    )

    if list(reference_features.columns) != (
        engine.model_features
    ):
        raise RuntimeError(
            "Reference feature order mismatch."
        )

    (
        reference_model,
        reference_parameters,
        training_time,
    ) = train_final_model(
        reference_features,
        targets,
        config,
        number_of_trees,
    )

    if reference_parameters != engine.metadata[
        "model_parameters"
    ]:
        raise RuntimeError(
            "Reproduced model parameters mismatch."
        )

    checks = []

    # Compare preprocessing scaler parameters.
    checks.append(
        compare_arrays(
            reference_pipeline.scaler.mean_,
            engine.pipeline.scaler.mean_,
            "Scaler mean reproduction",
        )
    )

    checks.append(
        compare_arrays(
            reference_pipeline.scaler.scale_,
            engine.pipeline.scaler.scale_,
            "Scaler scale reproduction",
        )
    )

    checks.append(
        compare_arrays(
            reference_pipeline.scaler.var_,
            engine.pipeline.scaler.var_,
            "Scaler variance reproduction",
        )
    )

    # Compare all engineered training features.
    _, loaded_features = engine.transform_input(
        raw_df
    )

    checks.append(
        compare_arrays(
            reference_features.to_numpy(),
            loaded_features.to_numpy(),
            "Preprocessing reproduction",
        )
    )

    # Compare raw model predictions.
    reference_predictions = np.asarray(
        reference_model.predict(
            reference_features
        ),
        dtype=np.float64,
    )

    loaded_predictions = np.asarray(
        engine.model.predict(
            loaded_features
        ),
        dtype=np.float64,
    )

    checks.append(
        compare_arrays(
            reference_predictions,
            loaded_predictions,
            "Raw prediction reproduction",
        )
    )

    # Compare postprocessed RUL predictions.
    expected_rul = clip_predictions(
        reference_predictions,
        engine.rul_cap,
    )

    actual_rul = engine.predict(
        raw_df
    )["Predicted_RUL"].to_numpy()

    checks.append(
        compare_arrays(
            expected_rul,
            actual_rul,
            "End-to-end RUL reproduction",
        )
    )

    # Direct serialization round-trip of the
    # reproduced in-memory model.
    from tempfile import TemporaryDirectory
    from pathlib import Path
    from xgboost import XGBRegressor

    with TemporaryDirectory() as temporary_dir:

        temporary_path = (
            Path(temporary_dir)
            / "verification_model.json"
        )

        reference_model.save_model(
            str(temporary_path)
        )

        reloaded_model = XGBRegressor()

        reloaded_model.load_model(
            str(temporary_path)
        )

        roundtrip_predictions = (
            reloaded_model.predict(
                reference_features
            )
        )

        checks.append(
            compare_arrays(
                reference_predictions,
                roundtrip_predictions,
                "Direct serialization round-trip",
            )
        )

    for check in checks:

        print(
            f"{check['check']}: "
            f"{check['status']} | "
            f"Max difference="
            f"{check['maximum_absolute_difference']:.12g}"
        )

    return {
        "status": "PASSED",
        "training_observations": len(raw_df),
        "training_engines": int(
            raw_df["engine_id"].nunique()
        ),
        "number_of_trees": number_of_trees,
        "reproduction_training_time_seconds": (
            training_time
        ),
        "dataset_sha256": actual_dataset_hash,
        "checks": checks,
    }


# --------------------------------------------------
# Latency measurement
# --------------------------------------------------

def measure_latency(
    function,
    warmup_runs=WARMUP_RUNS,
    benchmark_runs=BENCHMARK_RUNS,
):

    if warmup_runs < 0:
        raise ValueError(
            "Warmup runs cannot be negative."
        )

    if benchmark_runs < 1:
        raise ValueError(
            "At least one benchmark run is required."
        )

    for _ in range(warmup_runs):
        function()

    measurements = []

    for _ in range(benchmark_runs):

        start = time.perf_counter_ns()

        function()

        elapsed = (
            time.perf_counter_ns() - start
        ) / 1_000_000

        measurements.append(elapsed)

    measurements = np.asarray(
        measurements,
        dtype=np.float64,
    )

    if not np.isfinite(measurements).all():
        raise RuntimeError(
            "Invalid latency measurements."
        )

    if np.any(measurements <= 0):
        raise RuntimeError(
            "Non-positive latency measurement."
        )

    return {
        "warmup_runs": warmup_runs,
        "benchmark_runs": benchmark_runs,
        "mean_latency_ms": float(
            measurements.mean()
        ),
        "median_latency_ms": float(
            np.median(measurements)
        ),
        "minimum_latency_ms": float(
            measurements.min()
        ),
        "maximum_latency_ms": float(
            measurements.max()
        ),
        "p95_latency_ms": float(
            np.percentile(measurements, 95)
        ),
        "p99_latency_ms": float(
            np.percentile(measurements, 99)
        ),
        "std_latency_ms": float(
            measurements.std(ddof=0)
        ),
    }


# --------------------------------------------------
# Benchmark workloads
# --------------------------------------------------

def create_benchmark_workloads(raw_df):

    workloads = {
        "Single_Engine_Cycle_1": raw_df.loc[
            (raw_df["engine_id"] == 1)
            & (raw_df["cycle"] == 1)
        ].copy(),

        "Single_Engine_50_Cycles": raw_df.loc[
            (raw_df["engine_id"] == 1)
            & (raw_df["cycle"] <= 50)
        ].copy(),

        "Single_Engine_100_Cycles": raw_df.loc[
            (raw_df["engine_id"] == 1)
            & (raw_df["cycle"] <= 100)
        ].copy(),

        "Single_Engine_Full_History": raw_df.loc[
            raw_df["engine_id"] == 1
        ].copy(),

        "Three_Engines_100_Cycles": raw_df.loc[
            raw_df["engine_id"].isin([1, 2, 3])
            & (raw_df["cycle"] <= 100)
        ].copy(),

        "Ten_Engines_100_Cycles": raw_df.loc[
            raw_df["engine_id"].isin(
                range(1, 11)
            )
            & (raw_df["cycle"] <= 100)
        ].copy(),

        "Full_Training_Dataset": raw_df.copy(),
    }

    for name, workload in workloads.items():

        if workload.empty:
            raise RuntimeError(
                f"Empty benchmark workload: {name}"
            )

    return workloads


# --------------------------------------------------
# Inference benchmark
# --------------------------------------------------

def run_latency_benchmark(
    engine,
    raw_df,
):

    workloads = create_benchmark_workloads(
        raw_df
    )

    results = []

    for name, workload in workloads.items():

        print(f"\nBenchmarking {name}...")

        _, features = engine.transform_input(
            workload
        )

        number_of_rows = len(workload)

        number_of_engines = int(
            workload["engine_id"].nunique()
        )

        benchmark_functions = {
            "Preprocessing": lambda: (
                engine.transform_input(workload)
            ),

            "Model_Only": lambda: (
                engine.model.predict(features)
            ),

            "End_to_End": lambda: (
                engine.predict(workload)
            ),

            "Latest_Per_Engine": lambda: (
                engine.predict_latest(workload)
            ),
        }

        for benchmark_type, function in (
            benchmark_functions.items()
        ):

            # Full dataset benchmark is more expensive.
            runs = (
                10
                if name == "Full_Training_Dataset"
                else BENCHMARK_RUNS
            )

            latency = measure_latency(
                function,
                warmup_runs=WARMUP_RUNS,
                benchmark_runs=runs,
            )

            result = {
                "Workload": name,
                "Benchmark_Type": benchmark_type,
                "Number_of_Observations": number_of_rows,
                "Number_of_Engines": number_of_engines,
                **latency,
            }

            if benchmark_type in {
                "Model_Only",
                "End_to_End",
            }:

                result["Observations_Per_Second"] = (
                    number_of_rows
                    / (
                        latency["mean_latency_ms"]
                        / 1000
                    )
                )

            else:

                result["Observations_Per_Second"] = None

            results.append(result)

            print(
                f"{benchmark_type}: "
                f"Median="
                f"{latency['median_latency_ms']:.4f} ms | "
                f"P95="
                f"{latency['p95_latency_ms']:.4f} ms"
            )

    return pd.DataFrame(results)


# --------------------------------------------------
# Save benchmark plots
# --------------------------------------------------

def save_benchmark_plots(
    benchmark_df,
    report_dir,
):

    import matplotlib.pyplot as plt

    figures_dir = report_dir / "figures"

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected = benchmark_df.loc[
        benchmark_df["Benchmark_Type"]
        == "End_to_End"
    ].sort_values(
        "Number_of_Observations"
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        selected["Number_of_Observations"],
        selected["median_latency_ms"],
        marker="o",
        label="Median",
    )

    ax.plot(
        selected["Number_of_Observations"],
        selected["p95_latency_ms"],
        marker="s",
        label="P95",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel("Input observations")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("XGBoost End-to-End Inference Latency")

    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        figures_dir / "inference_latency.png",
        dpi=180,
    )

    plt.close(fig)

    pivot = benchmark_df.pivot(
        index="Workload",
        columns="Benchmark_Type",
        values="median_latency_ms",
    )

    fig, ax = plt.subplots(
        figsize=(13, 7)
    )

    pivot.plot.bar(
        ax=ax,
        logy=True,
    )

    ax.set_ylabel("Median latency (ms)")
    ax.set_title("Inference Component Benchmark")
    ax.tick_params(
        axis="x",
        labelrotation=25,
    )

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.tight_layout()

    fig.savefig(
        figures_dir / "component_latency.png",
        dpi=180,
    )

    plt.close(fig)


# --------------------------------------------------
# Complete verification workflow
# --------------------------------------------------

def run_final_verification():

    start_time = time.perf_counter()

    config = load_final_config()

    report_dir = resolve_project_path(
        config["artifacts"]["report_directory"]
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n--- Final XGBoost Verification ---")

    engine = XGBoostInferenceEngine()

    print("Artifact integrity: PASSED")

    raw_df = load_dataset(
        subset="FD001",
        split="train",
    )

    raw_df = raw_df.sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    reproduction = verify_training_reproduction(
        engine,
        config,
        raw_df,
    )

    print("\n--- Model Loading Benchmark ---")

    loading_benchmark = measure_latency(
        lambda: XGBoostInferenceEngine(),
        warmup_runs=2,
        benchmark_runs=10,
    )

    print(
        f"Median loading time: "
        f"{loading_benchmark['median_latency_ms']:.4f} ms"
    )

    print("\n--- Inference Latency Benchmark ---")

    benchmark_df = run_latency_benchmark(
        engine,
        raw_df,
    )

    benchmark_df.to_csv(
        report_dir / "inference_benchmark.csv",
        index=False,
    )

    save_benchmark_plots(
        benchmark_df,
        report_dir,
    )

    runtime = (
        time.perf_counter() - start_time
    )

    verification_report = {
        "status": "PASSED",
        "verified_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_version": engine.metadata[
            "model_version"
        ],
        "artifact_verification": (
            engine.artifact_verification
        ),
        "training_reproduction": reproduction,
        "model_loading_benchmark": (
            loading_benchmark
        ),
        "number_of_benchmark_records": (
            len(benchmark_df)
        ),
        "benchmark_device": "cpu",
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
        "official_test_evaluated": False,
        "runtime_seconds": runtime,
    }

    save_json(
        verification_report,
        report_dir / "verification_report.json",
    )

    # Update metadata only after all checks pass.
    metadata = engine.metadata.copy()

    metadata["artifact_status"] = "VERIFIED"

    metadata["verification"] = {
        "status": "PASSED",
        "verified_at_utc": verification_report[
            "verified_at_utc"
        ],
        "training_reproduction": "PASSED",
        "artifact_integrity": "PASSED",
        "benchmark_records": len(benchmark_df),
        "official_test_evaluated": False,
    }

    save_json(
        metadata,
        DEFAULT_MODEL_DIR / "model_metadata.json",
    )

    save_json(
        metadata,
        report_dir / "training_metadata.json",
    )

    # Confirm the updated artifact can still load.
    verified_engine = XGBoostInferenceEngine()

    if verified_engine.metadata[
        "artifact_status"
    ] != "VERIFIED":
        raise RuntimeError(
            "Artifact status update failed."
        )

    print("\n--- Final Benchmark Summary ---")

    display_columns = [
        "Workload",
        "Benchmark_Type",
        "Number_of_Observations",
        "median_latency_ms",
        "p95_latency_ms",
    ]

    print(
        benchmark_df[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(
        f"\nTotal benchmark records: "
        f"{len(benchmark_df)}"
    )

    print(f"Total runtime: {runtime:.2f}s")

    print("Artifact status: VERIFIED")

    print("Official test evaluated: NO")

    print(
        "\nAll final verification checks passed."
    )

    return verification_report


if __name__ == "__main__":

    run_final_verification()
