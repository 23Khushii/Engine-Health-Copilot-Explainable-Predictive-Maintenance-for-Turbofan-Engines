
import copy
import json

import numpy as np
import pandas as pd
import pytest

from xgboost import XGBRegressor

from src.models import xgboost_inference as inference

from src.models.final_xgboost import (
    calculate_file_hash,
)

from src.preprocessing.data_loader import COLUMNS

from src.preprocessing.advanced_pipeline import (
    AdvancedPreprocessingPipeline,
)


# --------------------------------------------------
# Synthetic engine histories
# --------------------------------------------------

@pytest.fixture(scope="module")
def raw_data():

    rng = np.random.default_rng(42)

    rows = []

    for engine_id in range(1, 5):

        for cycle in range(1, 31):

            sensors = [
                float(
                    sensor_id
                    + engine_id * 0.1
                    + cycle * 0.02
                    + rng.normal(0, 0.01)
                )
                for sensor_id in range(1, 22)
            ]

            for sensor_id in [1, 5, 10, 16, 18, 19]:

                sensors[sensor_id - 1] = float(
                    sensor_id
                )

            rows.append([
                engine_id,
                cycle,
                0.0,
                0.0,
                100.0,
                *sensors,
            ])

    return pd.DataFrame(
        rows,
        columns=COLUMNS,
    )


# --------------------------------------------------
# Temporary serialized model
# --------------------------------------------------

@pytest.fixture(scope="module")
def artifact_directory(
    tmp_path_factory,
    raw_data,
):

    directory = tmp_path_factory.mktemp(
        "xgboost_inference_artifacts"
    )

    pipeline = AdvancedPreprocessingPipeline(
        feature_config="F5",
        rul_cap=175,
    )

    processed = pipeline.fit_transform(
        raw_data
    )

    features = pipeline.get_model_features()

    model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=10,
        max_depth=2,
        learning_rate=0.1,
        random_state=42,
        n_jobs=1,
        tree_method="hist",
        device="cpu",
    )

    model.fit(
        processed[features],
        processed["RUL_capped"],
    )

    pipeline.save(
        directory / "preprocessing"
    )

    model.save_model(
        str(directory / "xgboost_model.json")
    )

    hashes = {
        name: calculate_file_hash(
            directory / relative_path
        )
        for name, relative_path
        in inference.REQUIRED_ARTIFACTS.items()
    }

    metadata = {
        "model_name": "Synthetic XGBoost",
        "model_version": "test",
        "dataset": "FD001",
        "feature_configuration": "F5",
        "number_of_features": len(features),
        "model_features": list(features),
        "selected_sensors": list(
            pipeline.selected_sensors
        ),
        "constant_sensors": list(
            pipeline.constant_sensors
        ),
        "rul_cap": 175,
        "number_of_trees": 10,
        "artifact_hashes": hashes,
        "artifact_status": "VERIFIED",
    }

    (directory / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    return directory


@pytest.fixture(scope="module")
def engine(artifact_directory):

    return inference.XGBoostInferenceEngine(
        artifact_directory
    )


@pytest.fixture
def copied_artifacts(
    artifact_directory,
    tmp_path,
):

    import shutil

    destination = tmp_path / "artifacts"

    shutil.copytree(
        artifact_directory,
        destination,
    )

    return destination


def update_metadata(directory, changes):

    path = directory / "model_metadata.json"

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    metadata.update(changes)

    path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )


# --------------------------------------------------
# Metadata validation
# --------------------------------------------------

def test_load_model_metadata(
    artifact_directory,
):

    metadata = inference.load_model_metadata(
        artifact_directory
    )

    assert metadata["dataset"] == "FD001"

    assert metadata["number_of_features"] == 76

    assert metadata["number_of_trees"] == 10

    assert metadata["rul_cap"] == 175


def test_missing_metadata(tmp_path):

    with pytest.raises(FileNotFoundError):

        inference.load_model_metadata(tmp_path)


def test_invalid_metadata_structure(
    copied_artifacts,
):

    path = copied_artifacts / "model_metadata.json"

    path.write_text(
        "[]",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        inference.load_model_metadata(
            copied_artifacts
        )


def test_invalid_metadata_json(
    copied_artifacts,
):

    path = copied_artifacts / "model_metadata.json"

    path.write_text(
        "{invalid",
        encoding="utf-8",
    )

    with pytest.raises(json.JSONDecodeError):

        inference.load_model_metadata(
            copied_artifacts
        )


@pytest.mark.parametrize(
    "field",
    [
        "model_name",
        "model_version",
        "dataset",
        "feature_configuration",
        "number_of_features",
        "model_features",
        "selected_sensors",
        "constant_sensors",
        "rul_cap",
        "number_of_trees",
        "artifact_hashes",
        "artifact_status",
    ],
)
def test_missing_metadata_fields(
    copied_artifacts,
    field,
):

    path = copied_artifacts / "model_metadata.json"

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    del metadata[field]

    path.write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        inference.load_model_metadata(
            copied_artifacts
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset", "FD002"),
        ("feature_configuration", "F7"),
        ("rul_cap", 125),
        ("number_of_features", 75),
        ("number_of_trees", 0),
        ("number_of_trees", -1),
        ("number_of_trees", 1.5),
        ("number_of_trees", True),
        ("number_of_trees", "10"),
        ("artifact_status", "UNKNOWN"),
        ("model_features", None),
        ("model_features", "sensor_2"),
        ("model_features", [1] * 76),
        ("model_features", [""] * 76),
        ("model_features", ["duplicate"] * 76),
    ],
)
def test_invalid_metadata_values(
    copied_artifacts,
    field,
    value,
):

    update_metadata(
        copied_artifacts,
        {field: value},
    )

    with pytest.raises(ValueError):

        inference.load_model_metadata(
            copied_artifacts
        )


def test_pending_verification_status_allowed(
    copied_artifacts,
):

    update_metadata(
        copied_artifacts,
        {
            "artifact_status":
                "TRAINED_PENDING_RELOAD_VERIFICATION"
        },
    )

    metadata = inference.load_model_metadata(
        copied_artifacts
    )

    assert metadata["artifact_status"] == (
        "TRAINED_PENDING_RELOAD_VERIFICATION"
    )


# --------------------------------------------------
# Artifact integrity tests
# --------------------------------------------------

def test_artifact_integrity(
    artifact_directory,
):

    metadata = inference.load_model_metadata(
        artifact_directory
    )

    results = inference.verify_artifact_integrity(
        artifact_directory,
        metadata,
    )

    assert set(results) == set(
        inference.REQUIRED_ARTIFACTS
    )

    for result in results.values():

        assert result["status"] == "VERIFIED"

        assert len(result["sha256"]) == 64

        assert result["size_bytes"] > 0


@pytest.mark.parametrize(
    "artifact",
    [
        "model",
        "scaler",
        "preprocessing_config",
    ],
)
def test_missing_artifact(
    copied_artifacts,
    artifact,
):

    path = (
        copied_artifacts
        / inference.REQUIRED_ARTIFACTS[artifact]
    )

    path.unlink()

    metadata = inference.load_model_metadata(
        copied_artifacts
    )

    with pytest.raises(FileNotFoundError):

        inference.verify_artifact_integrity(
            copied_artifacts,
            metadata,
        )


@pytest.mark.parametrize(
    "artifact",
    [
        "model",
        "scaler",
        "preprocessing_config",
    ],
)
def test_corrupted_artifact(
    copied_artifacts,
    artifact,
):

    path = (
        copied_artifacts
        / inference.REQUIRED_ARTIFACTS[artifact]
    )

    with path.open("ab") as file:

        file.write(b"corrupted")

    metadata = inference.load_model_metadata(
        copied_artifacts
    )

    with pytest.raises(
        RuntimeError,
        match="Artifact integrity check failed",
    ):

        inference.verify_artifact_integrity(
            copied_artifacts,
            metadata,
        )


@pytest.mark.parametrize(
    "invalid_hash",
    [
        None,
        "",
        "abc",
        123,
    ],
)
def test_invalid_artifact_hash(
    artifact_directory,
    invalid_hash,
):

    metadata = inference.load_model_metadata(
        artifact_directory
    )

    metadata["artifact_hashes"][
        "model"
    ] = invalid_hash

    with pytest.raises(ValueError):

        inference.verify_artifact_integrity(
            artifact_directory,
            metadata,
        )


def test_invalid_hash_dictionary(
    artifact_directory,
):

    metadata = inference.load_model_metadata(
        artifact_directory
    )

    metadata["artifact_hashes"] = []

    with pytest.raises(ValueError):

        inference.verify_artifact_integrity(
            artifact_directory,
            metadata,
        )


# --------------------------------------------------
# Input validation
# --------------------------------------------------

def test_valid_inference_input(raw_data):

    result = inference.validate_inference_input(
        raw_data
    )

    assert len(result) == 120

    assert list(result.columns) == list(COLUMNS)

    assert result["engine_id"].dtype == np.int64

    assert result["cycle"].dtype == np.int64


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        [],
        {},
        "invalid",
        np.array([1, 2, 3]),
    ],
)
def test_invalid_input_type(invalid):

    with pytest.raises(TypeError):

        inference.validate_inference_input(
            invalid
        )


def test_empty_input(raw_data):

    with pytest.raises(ValueError):

        inference.validate_inference_input(
            raw_data.iloc[:0]
        )


@pytest.mark.parametrize(
    "column",
    [
        "engine_id",
        "cycle",
        "setting_1",
        "setting_2",
        "setting_3",
        "sensor_1",
        "sensor_2",
        "sensor_21",
    ],
)
def test_missing_input_column(
    raw_data,
    column,
):

    with pytest.raises(ValueError):

        inference.validate_inference_input(
            raw_data.drop(columns=[column])
        )


@pytest.mark.parametrize(
    "column",
    [
        "RUL",
        "RUL_capped",
        "sample_weight",
        "unexpected_feature",
    ],
)
def test_unexpected_input_column(
    raw_data,
    column,
):

    invalid = raw_data.assign(
        **{column: 1}
    )

    with pytest.raises(ValueError):

        inference.validate_inference_input(
            invalid
        )


def test_duplicate_column_names(raw_data):

    invalid = pd.concat(
        [
            raw_data,
            raw_data[["sensor_2"]],
        ],
        axis=1,
    )

    with pytest.raises(ValueError):

        inference.validate_inference_input(
            invalid
        )


@pytest.mark.parametrize(
    "value",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_nonfinite_sensor_values(
    raw_data,
    value,
):

    invalid = raw_data.copy()

    invalid.loc[0, "sensor_2"] = value

    with pytest.raises(ValueError):

        inference.validate_inference_input(
            invalid
        )


@pytest.mark.parametrize(
    "value",
    [
        "invalid",
        "1.25",
        True,
        1 + 2j,
    ],
)
def test_invalid_sensor_types(
    raw_data,
    value,
):

    invalid = raw_data.assign(
        sensor_2=value
    )

    with pytest.raises(ValueError):

        inference.validate_inference_input(
            invalid
        )


@pytest.mark.parametrize(
    "column",
    ["engine_id", "cycle"],
)
@pytest.mark.parametrize(
    "value",
    [
        0,
        -1,
        1.5,
        np.nan,
        np.inf,
        float(2**63),
    ],
)
def test_invalid_identifier_values(
    raw_data,
    column,
    value,
):

    invalid = raw_data.copy()

    invalid[column] = (
        invalid[column].astype(float)
    )

    invalid.loc[0, column] = value

    with pytest.raises(ValueError):

        inference.validate_inference_input(
            invalid
        )


def test_duplicate_observation(raw_data):

    invalid = pd.concat(
        [raw_data, raw_data.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):

        inference.validate_inference_input(
            invalid
        )


@pytest.mark.parametrize(
    "missing_cycle",
    [1, 10, 20],
)
def test_incomplete_history(
    raw_data,
    missing_cycle,
):

    invalid = raw_data.loc[
        ~(
            (raw_data["engine_id"] == 1)
            & (
                raw_data["cycle"]
                == missing_cycle
            )
        )
    ]

    with pytest.raises(
        ValueError,
        match="complete observed history",
    ):

        inference.validate_inference_input(
            invalid
        )


def test_input_sorting(raw_data):

    shuffled = raw_data.sample(
        frac=1,
        random_state=42,
    )

    result = inference.validate_inference_input(
        shuffled
    )

    pd.testing.assert_frame_equal(
        result,
        raw_data.reset_index(drop=True),
        check_dtype=False,
    )


def test_column_order_independence(raw_data):

    reordered = raw_data[
        list(reversed(raw_data.columns))
    ]

    result = inference.validate_inference_input(
        reordered
    )

    pd.testing.assert_frame_equal(
        result,
        raw_data,
        check_dtype=False,
    )


def test_input_not_modified(raw_data):

    original = raw_data.copy(deep=True)

    inference.validate_inference_input(
        raw_data
    )

    pd.testing.assert_frame_equal(
        raw_data,
        original,
    )


# --------------------------------------------------
# Prediction output validation
# --------------------------------------------------

def test_prediction_output_clipping():

    result = inference.validate_prediction_output(
        [-20, 0, 50, 175, 200],
        expected_count=5,
        rul_cap=175,
    )

    np.testing.assert_array_equal(
        result,
        [0, 0, 50, 175, 175],
    )


@pytest.mark.parametrize(
    "predictions",
    [
        [np.nan, 1, 2],
        [np.inf, 1, 2],
        [-np.inf, 1, 2],
        [1, 2],
        [1, 2, 3, 4],
        [[1], [2], [3]],
        [],
    ],
)
def test_invalid_prediction_output(
    predictions,
):

    with pytest.raises(RuntimeError):

        inference.validate_prediction_output(
            predictions,
            expected_count=3,
            rul_cap=175,
        )


# --------------------------------------------------
# Model loading and compatibility
# --------------------------------------------------

def test_engine_loading(engine):

    assert engine.is_loaded is True

    assert engine.rul_cap == 175

    assert len(engine.model_features) == 76

    assert engine.load_time_seconds >= 0


def test_model_information(engine):

    result = engine.get_model_info()

    assert result["dataset"] == "FD001"

    assert result["number_of_features"] == 76

    assert result["number_of_trees"] == 10

    assert result["artifact_status"] == "VERIFIED"


def test_unloaded_engine_rejection(engine):

    unloaded = copy.copy(engine)

    unloaded.is_loaded = False

    with pytest.raises(RuntimeError):

        unloaded.ensure_loaded()


def test_tree_count_mismatch(
    copied_artifacts,
):

    update_metadata(
        copied_artifacts,
        {"number_of_trees": 999},
    )

    with pytest.raises(
        RuntimeError,
        match="tree count mismatch",
    ):

        inference.XGBoostInferenceEngine(
            copied_artifacts
        )


def test_feature_order_mismatch(
    copied_artifacts,
):

    metadata = inference.load_model_metadata(
        copied_artifacts
    )

    features = list(
        reversed(metadata["model_features"])
    )

    update_metadata(
        copied_artifacts,
        {"model_features": features},
    )

    with pytest.raises(
        RuntimeError,
        match="feature order mismatch",
    ):

        inference.XGBoostInferenceEngine(
            copied_artifacts
        )


@pytest.mark.parametrize(
    "field",
    [
        "selected_sensors",
        "constant_sensors",
    ],
)
def test_sensor_metadata_mismatch(
    copied_artifacts,
    field,
):

    update_metadata(
        copied_artifacts,
        {field: []},
    )

    with pytest.raises(RuntimeError):

        inference.XGBoostInferenceEngine(
            copied_artifacts
        )


# --------------------------------------------------
# Actual inference tests
# --------------------------------------------------

def test_transform_input(
    engine,
    raw_data,
):

    processed, features = (
        engine.transform_input(raw_data)
    )

    assert features.shape == (120, 76)

    assert len(processed) == 120

    assert list(features.columns) == (
        engine.model_features
    )

    assert np.isfinite(
        features.to_numpy()
    ).all()

    assert "RUL" not in processed.columns

    assert "RUL_capped" not in processed.columns


def test_batch_prediction(
    engine,
    raw_data,
):

    result = engine.predict(raw_data)

    assert result.shape == (120, 4)

    assert list(result.columns) == (
        inference.PREDICTION_COLUMNS
    )

    assert np.isfinite(
        result["Predicted_RUL"]
    ).all()

    assert result["Predicted_RUL"].between(
        0, 175
    ).all()


def test_latest_prediction(
    engine,
    raw_data,
):

    result = engine.predict_latest(
        raw_data
    )

    assert len(result) == 4

    assert result["engine_id"].tolist() == [
        1, 2, 3, 4
    ]

    assert result["cycle"].tolist() == [
        30, 30, 30, 30
    ]


def test_latest_matches_batch(
    engine,
    raw_data,
):

    batch = engine.predict(raw_data)

    expected = batch.groupby(
        "engine_id"
    ).tail(1).reset_index(drop=True)

    actual = engine.predict_latest(
        raw_data
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
    )


@pytest.mark.parametrize(
    "engine_id",
    [1, 2, 3, 4],
)
def test_single_engine_prediction(
    engine,
    raw_data,
    engine_id,
):

    result = engine.predict_engine(
        raw_data,
        engine_id,
    )

    assert len(result) == 1

    assert result.iloc[0]["engine_id"] == (
        engine_id
    )

    assert result.iloc[0]["cycle"] == 30


@pytest.mark.parametrize(
    "engine_id",
    [
        0,
        -1,
        1.5,
        True,
        False,
        "1",
        None,
        999,
    ],
)
def test_invalid_engine_id(
    engine,
    raw_data,
    engine_id,
):

    with pytest.raises(ValueError):

        engine.predict_engine(
            raw_data,
            engine_id,
        )


def test_predict_engine_invalid_type(engine):

    with pytest.raises(TypeError):

        engine.predict_engine([], 1)


def test_predict_engine_missing_id(
    engine,
    raw_data,
):

    with pytest.raises(ValueError):

        engine.predict_engine(
            raw_data.drop(columns=["engine_id"]),
            1,
        )


def test_single_cycle_inference(
    engine,
    raw_data,
):

    sample = raw_data.loc[
        (raw_data["engine_id"] == 1)
        & (raw_data["cycle"] == 1)
    ]

    result = engine.predict(sample)

    assert len(result) == 1

    assert np.isfinite(
        result["Predicted_RUL"]
    ).all()


# --------------------------------------------------
# Temporal causality and engine isolation
# --------------------------------------------------

@pytest.mark.parametrize(
    "cutoff",
    [1, 5, 10, 20, 29],
)
def test_temporal_prefix_invariance(
    engine,
    raw_data,
    cutoff,
):

    full = engine.predict(raw_data)

    prefix_data = raw_data.loc[
        raw_data["cycle"] <= cutoff
    ]

    actual = engine.predict(
        prefix_data
    )

    expected = full.loc[
        full["cycle"] <= cutoff
    ].reset_index(drop=True)

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )


def test_engine_isolation(
    engine,
    raw_data,
):

    original = engine.predict_engine(
        raw_data,
        1,
    )

    modified = raw_data.copy()

    modified.loc[
        modified["engine_id"] == 2,
        "sensor_2",
    ] += 1000

    actual = engine.predict_engine(
        modified,
        1,
    )

    pd.testing.assert_frame_equal(
        original,
        actual,
    )


def test_batch_engine_isolation(
    engine,
    raw_data,
):

    original = engine.predict(raw_data)

    modified = raw_data.copy()

    modified.loc[
        modified["engine_id"] == 2,
        "sensor_2",
    ] += 1000

    actual = engine.predict(modified)

    pd.testing.assert_frame_equal(
        original.loc[
            original["engine_id"] == 1
        ].reset_index(drop=True),
        actual.loc[
            actual["engine_id"] == 1
        ].reset_index(drop=True),
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )


def test_prediction_order_independence(
    engine,
    raw_data,
):

    expected = engine.predict(raw_data)

    shuffled = raw_data.sample(
        frac=1,
        random_state=123,
    )

    actual = engine.predict(shuffled)

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )


def test_repeated_prediction_consistency(
    engine,
    raw_data,
):

    first = engine.predict(raw_data)

    second = engine.predict(raw_data)

    pd.testing.assert_frame_equal(
        first,
        second,
    )


def test_repeated_loading_consistency(
    engine,
    artifact_directory,
    raw_data,
):

    second_engine = (
        inference.XGBoostInferenceEngine(
            artifact_directory
        )
    )

    pd.testing.assert_frame_equal(
        engine.predict(raw_data),
        second_engine.predict(raw_data),
        check_exact=False,
        rtol=1e-6,
        atol=1e-6,
    )


def test_scaler_not_refitted(
    engine,
    raw_data,
):

    original_mean = (
        engine.pipeline.scaler.mean_.copy()
    )

    original_scale = (
        engine.pipeline.scaler.scale_.copy()
    )

    modified = raw_data.copy()

    modified["sensor_2"] += 100

    engine.predict(modified)

    np.testing.assert_array_equal(
        engine.pipeline.scaler.mean_,
        original_mean,
    )

    np.testing.assert_array_equal(
        engine.pipeline.scaler.scale_,
        original_scale,
    )


def test_prediction_input_not_modified(
    engine,
    raw_data,
):

    original = raw_data.copy(deep=True)

    engine.predict(raw_data)

    pd.testing.assert_frame_equal(
        original,
        raw_data,
    )
