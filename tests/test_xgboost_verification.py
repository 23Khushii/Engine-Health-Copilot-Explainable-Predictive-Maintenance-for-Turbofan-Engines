
import numpy as np
import pandas as pd
import pytest

from src.models import xgboost_verification as verification


# --------------------------------------------------
# Numerical comparison tests
# --------------------------------------------------

def test_exact_array_match():

    result = verification.compare_arrays(
        [1, 2, 3],
        [1, 2, 3],
        "Exact comparison",
    )

    assert result["status"] == "PASSED"
    assert result["exact_match"] is True
    assert result["number_of_values"] == 3
    assert result["maximum_absolute_difference"] == 0
    assert result["mean_absolute_difference"] == 0


def test_approximate_array_match():

    result = verification.compare_arrays(
        [1.0, 2.0, 3.0],
        [1.0000001, 2.0, 3.0],
        "Approximate comparison",
    )

    assert result["status"] == "PASSED"
    assert result["exact_match"] is False
    assert result["maximum_absolute_difference"] > 0


def test_multidimensional_comparison():

    values = np.arange(12).reshape(3, 4)

    result = verification.compare_arrays(
        values,
        values.copy(),
        "Matrix comparison",
    )

    assert result["number_of_values"] == 12
    assert result["exact_match"] is True


@pytest.mark.parametrize(
    "expected,actual",
    [
        ([1, 2], [1]),
        ([1, 2], [[1, 2]]),
        ([[1], [2]], [1, 2]),
    ],
)
def test_array_shape_mismatch(expected, actual):

    with pytest.raises(RuntimeError):

        verification.compare_arrays(
            expected,
            actual,
            "Shape mismatch",
        )


def test_empty_array_comparison():

    with pytest.raises(ValueError):

        verification.compare_arrays(
            [],
            [],
            "Empty comparison",
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_invalid_expected_values(value):

    with pytest.raises(RuntimeError):

        verification.compare_arrays(
            [value, 2],
            [1, 2],
            "Invalid expected values",
        )


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_invalid_actual_values(value):

    with pytest.raises(RuntimeError):

        verification.compare_arrays(
            [1, 2],
            [value, 2],
            "Invalid actual values",
        )


@pytest.mark.parametrize(
    "expected,actual",
    [
        ([1, 2], [1, 3]),
        ([0, 0], [0, 0.001]),
        ([100, 200], [100, 201]),
    ],
)
def test_numerical_mismatch(expected, actual):

    with pytest.raises(AssertionError):

        verification.compare_arrays(
            expected,
            actual,
            "Numerical mismatch",
        )


# --------------------------------------------------
# Latency measurement tests
# --------------------------------------------------

def test_latency_measurement():

    calls = []

    def operation():
        calls.append(1)

    result = verification.measure_latency(
        operation,
        warmup_runs=2,
        benchmark_runs=5,
    )

    assert len(calls) == 7
    assert result["warmup_runs"] == 2
    assert result["benchmark_runs"] == 5
    assert result["mean_latency_ms"] > 0
    assert result["std_latency_ms"] >= 0


def test_latency_percentile_order():

    result = verification.measure_latency(
        lambda: sum(range(100)),
        warmup_runs=1,
        benchmark_runs=10,
    )

    assert (
        result["minimum_latency_ms"]
        <= result["median_latency_ms"]
        <= result["p95_latency_ms"]
        <= result["p99_latency_ms"]
        <= result["maximum_latency_ms"]
    )


def test_latency_without_warmup():

    calls = []

    result = verification.measure_latency(
        lambda: calls.append(1),
        warmup_runs=0,
        benchmark_runs=3,
    )

    assert len(calls) == 3
    assert result["warmup_runs"] == 0


def test_single_benchmark_run():

    result = verification.measure_latency(
        lambda: sum(range(100)),
        warmup_runs=0,
        benchmark_runs=1,
    )

    assert result["std_latency_ms"] == 0

    assert (
        result["minimum_latency_ms"]
        == result["maximum_latency_ms"]
    )


@pytest.mark.parametrize(
    "warmup_runs",
    [-1, -5, -100],
)
def test_invalid_warmup_count(warmup_runs):

    with pytest.raises(ValueError):

        verification.measure_latency(
            lambda: None,
            warmup_runs=warmup_runs,
            benchmark_runs=5,
        )


@pytest.mark.parametrize(
    "benchmark_runs",
    [0, -1, -10],
)
def test_invalid_benchmark_count(benchmark_runs):

    with pytest.raises(ValueError):

        verification.measure_latency(
            lambda: None,
            warmup_runs=0,
            benchmark_runs=benchmark_runs,
        )


def test_zero_latency_rejection(monkeypatch):

    monkeypatch.setattr(
        verification.time,
        "perf_counter_ns",
        lambda: 100,
    )

    with pytest.raises(RuntimeError):

        verification.measure_latency(
            lambda: None,
            warmup_runs=0,
            benchmark_runs=1,
        )


def test_negative_latency_rejection(monkeypatch):

    timestamps = iter([200, 100])

    monkeypatch.setattr(
        verification.time,
        "perf_counter_ns",
        lambda: next(timestamps),
    )

    with pytest.raises(RuntimeError):

        verification.measure_latency(
            lambda: None,
            warmup_runs=0,
            benchmark_runs=1,
        )


def test_latency_operation_failure():

    def operation():
        raise RuntimeError("Operation failed")

    with pytest.raises(
        RuntimeError,
        match="Operation failed",
    ):

        verification.measure_latency(
            operation,
            warmup_runs=0,
            benchmark_runs=1,
        )


# --------------------------------------------------
# Benchmark workload fixtures
# --------------------------------------------------

@pytest.fixture
def raw_data():

    return pd.DataFrame(
        [
            (engine_id, cycle)
            for engine_id in range(1, 11)
            for cycle in range(1, 121)
        ],
        columns=["engine_id", "cycle"],
    )


# --------------------------------------------------
# Workload creation tests
# --------------------------------------------------

def test_benchmark_workload_count(raw_data):

    workloads = (
        verification.create_benchmark_workloads(
            raw_data
        )
    )

    assert len(workloads) == 7


@pytest.mark.parametrize(
    "name,expected_rows,expected_engines",
    [
        ("Single_Engine_Cycle_1", 1, 1),
        ("Single_Engine_50_Cycles", 50, 1),
        ("Single_Engine_100_Cycles", 100, 1),
        ("Single_Engine_Full_History", 120, 1),
        ("Three_Engines_100_Cycles", 300, 3),
        ("Ten_Engines_100_Cycles", 1000, 10),
        ("Full_Training_Dataset", 1200, 10),
    ],
)
def test_workload_sizes(
    raw_data,
    name,
    expected_rows,
    expected_engines,
):

    workloads = (
        verification.create_benchmark_workloads(
            raw_data
        )
    )

    workload = workloads[name]

    assert len(workload) == expected_rows

    assert (
        workload["engine_id"].nunique()
        == expected_engines
    )


def test_empty_workload_rejection(raw_data):

    invalid = raw_data.loc[
        raw_data["engine_id"] != 1
    ]

    with pytest.raises(RuntimeError):

        verification.create_benchmark_workloads(
            invalid
        )


def test_workload_input_not_modified(raw_data):

    original = raw_data.copy(deep=True)

    verification.create_benchmark_workloads(
        raw_data
    )

    pd.testing.assert_frame_equal(
        original,
        raw_data,
    )


def test_workload_independent_copy(raw_data):

    workloads = (
        verification.create_benchmark_workloads(
            raw_data
        )
    )

    workloads[
        "Full_Training_Dataset"
    ].loc[0, "cycle"] = 999

    assert raw_data.loc[0, "cycle"] == 1


# --------------------------------------------------
# Mock inference engine
# --------------------------------------------------

class DummyModel:

    def predict(self, features):

        return np.full(
            len(features),
            50.0,
        )


class DummyEngine:

    def __init__(self):

        self.model = DummyModel()

    def transform_input(self, raw_df):

        features = pd.DataFrame({
            "feature": np.ones(len(raw_df))
        })

        return raw_df.copy(), features

    def predict(self, raw_df):

        result = raw_df.copy()

        result["Predicted_RUL"] = 50.0

        return result

    def predict_latest(self, raw_df):

        return (
            self.predict(raw_df)
            .groupby("engine_id")
            .tail(1)
        )


@pytest.fixture
def benchmark_data(raw_data, monkeypatch):

    # Keep tests fast and deterministic.
    # Execute each benchmark operation once.

    def mock_measure_latency(
        function,
        warmup_runs=5,
        benchmark_runs=30,
    ):

        function()

        return {
            "warmup_runs": warmup_runs,
            "benchmark_runs": benchmark_runs,
            "mean_latency_ms": 10.0,
            "median_latency_ms": 10.0,
            "minimum_latency_ms": 8.0,
            "maximum_latency_ms": 12.0,
            "p95_latency_ms": 11.5,
            "p99_latency_ms": 11.9,
            "std_latency_ms": 1.0,
        }

    monkeypatch.setattr(
        verification,
        "measure_latency",
        mock_measure_latency,
    )

    return verification.run_latency_benchmark(
        DummyEngine(),
        raw_data,
    )


# --------------------------------------------------
# Benchmark orchestration tests
# --------------------------------------------------

def test_benchmark_record_count(benchmark_data):

    assert len(benchmark_data) == 28


def test_benchmark_categories(benchmark_data):

    assert set(
        benchmark_data["Benchmark_Type"]
    ) == {
        "Preprocessing",
        "Model_Only",
        "End_to_End",
        "Latest_Per_Engine",
    }


def test_four_records_per_workload(benchmark_data):

    counts = benchmark_data.groupby(
        "Workload"
    ).size()

    assert len(counts) == 7

    assert (counts == 4).all()


def test_no_duplicate_benchmark_records(
    benchmark_data,
):

    assert not benchmark_data.duplicated(
        ["Workload", "Benchmark_Type"]
    ).any()


def test_benchmark_run_counts(benchmark_data):

    full = benchmark_data.loc[
        benchmark_data["Workload"]
        == "Full_Training_Dataset"
    ]

    other = benchmark_data.loc[
        benchmark_data["Workload"]
        != "Full_Training_Dataset"
    ]

    assert (full["benchmark_runs"] == 10).all()

    assert (other["benchmark_runs"] == 30).all()


def test_benchmark_warmup_counts(benchmark_data):

    assert (
        benchmark_data["warmup_runs"] == 5
    ).all()


def test_benchmark_throughput(benchmark_data):

    selected = benchmark_data.loc[
        benchmark_data["Benchmark_Type"].isin(
            ["Model_Only", "End_to_End"]
        )
    ]

    expected = (
        selected["Number_of_Observations"]
        / 0.01
    )

    np.testing.assert_allclose(
        selected["Observations_Per_Second"],
        expected,
    )


def test_throughput_not_reported_for_other_types(
    benchmark_data,
):

    selected = benchmark_data.loc[
        benchmark_data["Benchmark_Type"].isin(
            ["Preprocessing", "Latest_Per_Engine"]
        )
    ]

    assert selected[
        "Observations_Per_Second"
    ].isna().all()


def test_benchmark_csv_roundtrip(
    benchmark_data,
    tmp_path,
):

    path = tmp_path / "benchmark.csv"

    benchmark_data.to_csv(
        path,
        index=False,
    )

    loaded = pd.read_csv(path)

    pd.testing.assert_frame_equal(
        benchmark_data,
        loaded,
        check_dtype=False,
    )


# --------------------------------------------------
# Plot generation tests
# --------------------------------------------------

def test_benchmark_plot_generation(
    benchmark_data,
    tmp_path,
):

    verification.save_benchmark_plots(
        benchmark_data,
        tmp_path,
    )

    figures = tmp_path / "figures"

    for filename in [
        "inference_latency.png",
        "component_latency.png",
    ]:

        path = figures / filename

        assert path.is_file()

        assert path.stat().st_size > 0

        # Validate PNG signature.
        assert path.read_bytes()[:8] == (
            b"\x89PNG\r\n\x1a\n"
        )


def test_plot_generation_does_not_modify_data(
    benchmark_data,
    tmp_path,
):

    original = benchmark_data.copy(deep=True)

    verification.save_benchmark_plots(
        benchmark_data,
        tmp_path,
    )

    pd.testing.assert_frame_equal(
        benchmark_data,
        original,
    )


def test_plot_generation_closes_figures(
    benchmark_data,
    tmp_path,
):

    import matplotlib.pyplot as plt

    existing = set(plt.get_fignums())

    verification.save_benchmark_plots(
        benchmark_data,
        tmp_path,
    )

    assert set(plt.get_fignums()) == existing
