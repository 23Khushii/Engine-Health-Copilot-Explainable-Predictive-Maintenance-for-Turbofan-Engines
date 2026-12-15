
import json

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.advanced_pipeline import (
    AdvancedPreprocessingPipeline
)

from src.preprocessing.advanced_features import (
    FeatureConfig,
    FEATURE_CONFIGS,
    get_feature_config
)

from src.preprocessing.pipeline import (
    PreprocessingPipeline
)

from src.preprocessing.data_loader import (
    SENSOR_COLUMNS
)


# --------------------------------------------------
# Synthetic dataset
# --------------------------------------------------

@pytest.fixture
def engine_data():

    rng = np.random.default_rng(42)

    rows = []

    for engine_id in range(1, 7):

        for cycle in range(1, 31):

            row = {
                "engine_id": engine_id,
                "cycle": cycle,
                "setting_1": 0.0,
                "setting_2": 0.0,
                "setting_3": 100.0
            }

            for index, sensor in enumerate(
                SENSOR_COLUMNS,
                start=1
            ):

                if index == 1:

                    row[sensor] = 100.0

                else:

                    row[sensor] = (
                        index * 10
                        + engine_id
                        + cycle * 0.2
                        + rng.normal(0, 0.1)
                    )

            rows.append(row)

    return pd.DataFrame(rows)


@pytest.fixture
def train_data(engine_data):

    return engine_data[
        engine_data["engine_id"] <= 4
    ].copy()


@pytest.fixture
def eval_data(engine_data):

    return engine_data[
        engine_data["engine_id"] > 4
    ].copy()


# --------------------------------------------------
# Initialization tests
# --------------------------------------------------

def test_default_initialization():

    pipeline = AdvancedPreprocessingPipeline()

    assert pipeline.feature_config.name == "F0"

    assert pipeline.rul_cap == 125

    assert pipeline.is_fitted is False


def test_custom_configuration():

    config = FeatureConfig(
        name="Custom",
        rolling_windows=(5, 10),
        ema_spans=(5,)
    )

    pipeline = AdvancedPreprocessingPipeline(
        feature_config=config
    )

    assert pipeline.feature_config == config


def test_invalid_configuration_name():

    with pytest.raises(ValueError):

        AdvancedPreprocessingPipeline(
            feature_config="F99"
        )


def test_invalid_configuration_type():

    with pytest.raises(TypeError):

        AdvancedPreprocessingPipeline(
            feature_config=123
        )


@pytest.mark.parametrize(
    "rul_cap",
    [0, -10, np.nan, np.inf]
)
def test_invalid_rul_cap(rul_cap):

    with pytest.raises(ValueError):

        AdvancedPreprocessingPipeline(
            rul_cap=rul_cap
        )


# --------------------------------------------------
# Fitting tests
# --------------------------------------------------

@pytest.mark.parametrize(
    "name",
    list(FEATURE_CONFIGS)
)
def test_pipeline_fit(train_data, name):

    pipeline = AdvancedPreprocessingPipeline(
        feature_config=name
    )

    returned = pipeline.fit(train_data)

    assert returned is pipeline

    assert pipeline.is_fitted

    assert len(pipeline.selected_sensors) == 20

    assert "sensor_1" in pipeline.constant_sensors

    assert "sensor_1" not in pipeline.selected_sensors


def test_all_constant_sensors(train_data):

    data = train_data.copy()

    for sensor in SENSOR_COLUMNS:

        data[sensor] = 1.0

    pipeline = AdvancedPreprocessingPipeline()

    with pytest.raises(ValueError):

        pipeline.fit(data)


def test_sensor_selection_training_only(
    train_data,
    eval_data
):

    pipeline = AdvancedPreprocessingPipeline()

    pipeline.fit(train_data)

    modified_eval = eval_data.copy()

    modified_eval["sensor_1"] = (
        modified_eval["cycle"] * 10
    )

    pipeline.transform(modified_eval)

    assert "sensor_1" not in (
        pipeline.selected_sensors
    )


# --------------------------------------------------
# Unfitted pipeline safeguards
# --------------------------------------------------

def test_unfitted_transform(eval_data):

    pipeline = AdvancedPreprocessingPipeline()

    with pytest.raises(RuntimeError):

        pipeline.transform(eval_data)


def test_unfitted_feature_schema():

    pipeline = AdvancedPreprocessingPipeline()

    with pytest.raises(RuntimeError):

        pipeline.get_model_features()


def test_unfitted_save(tmp_path):

    pipeline = AdvancedPreprocessingPipeline()

    with pytest.raises(RuntimeError):

        pipeline.save(tmp_path)


# --------------------------------------------------
# Feature count and schema
# --------------------------------------------------

@pytest.mark.parametrize(
    "name,expected",
    [
        ("F0", 81),
        ("F1", 201),
        ("F2", 141),
        ("F3", 101),
        ("F4", 141),
        ("F5", 101),
        ("F6", 161),
        ("F7", 441),
        ("F8", 440)
    ]
)
def test_feature_schema(
    train_data,
    name,
    expected
):

    pipeline = AdvancedPreprocessingPipeline(
        feature_config=name
    )

    result = pipeline.fit_transform(train_data)

    features = pipeline.get_model_features()

    assert len(features) == expected

    assert len(features) == len(set(features))

    assert result.shape == (
        len(train_data),
        expected + 4
    )

    assert set(features).issubset(result.columns)

    assert not result.columns.duplicated().any()


# --------------------------------------------------
# F0 backward compatibility
# --------------------------------------------------

def test_f0_original_training_equivalence(
    train_data
):

    original = PreprocessingPipeline()

    advanced = AdvancedPreprocessingPipeline(
        feature_config="F0"
    )

    expected = original.fit_transform(
        train_data
    )

    actual = advanced.fit_transform(
        train_data
    )

    assert advanced.get_model_features() == (
        original.get_model_features()
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=False,
        rtol=1e-7,
        atol=1e-7
    )


def test_f0_original_evaluation_equivalence(
    train_data,
    eval_data
):

    original = PreprocessingPipeline()

    advanced = AdvancedPreprocessingPipeline(
        feature_config="F0"
    )

    original.fit(train_data)

    advanced.fit(train_data)

    expected = original.transform(
        eval_data,
        include_rul=True
    )

    actual = advanced.transform(
        eval_data,
        include_rul=True
    )

    pd.testing.assert_frame_equal(
        actual,
        expected,
        check_exact=False,
        rtol=1e-7,
        atol=1e-7
    )


# --------------------------------------------------
# Scaling verification
# --------------------------------------------------

@pytest.mark.parametrize(
    "name",
    list(FEATURE_CONFIGS)
)
def test_scaler_isolation(
    train_data,
    eval_data,
    name
):

    pipeline = AdvancedPreprocessingPipeline(
        feature_config=name
    )

    pipeline.fit(train_data)

    mean_before = pipeline.scaler.mean_.copy()

    scale_before = pipeline.scaler.scale_.copy()

    variance_before = pipeline.scaler.var_.copy()

    pipeline.transform(eval_data)

    np.testing.assert_array_equal(
        pipeline.scaler.mean_,
        mean_before
    )

    np.testing.assert_array_equal(
        pipeline.scaler.scale_,
        scale_before
    )

    np.testing.assert_array_equal(
        pipeline.scaler.var_,
        variance_before
    )


def test_training_normalization(train_data):

    pipeline = AdvancedPreprocessingPipeline(
        feature_config="F7"
    )

    result = pipeline.fit_transform(train_data)

    features = pipeline.get_model_features()

    values = result[features].to_numpy()

    np.testing.assert_allclose(
        values.mean(axis=0),
        0.0,
        atol=1e-7
    )

    nonconstant = pipeline.scaler.var_ > 1e-12

    np.testing.assert_allclose(
        values[:, nonconstant].std(axis=0),
        1.0,
        atol=1e-7
    )


# --------------------------------------------------
# RUL labels
# --------------------------------------------------

def test_rul_labels(train_data):

    pipeline = AdvancedPreprocessingPipeline()

    result = pipeline.fit_transform(train_data)

    np.testing.assert_array_equal(
        result["RUL"],
        30 - result["cycle"]
    )


def test_custom_rul_cap(train_data):

    pipeline = AdvancedPreprocessingPipeline(
        rul_cap=10
    )

    result = pipeline.fit_transform(train_data)

    expected = np.minimum(
        result["RUL"],
        10
    )

    np.testing.assert_array_equal(
        result["RUL_capped"],
        expected
    )


def test_inference_without_labels(
    train_data,
    eval_data
):

    pipeline = AdvancedPreprocessingPipeline(
        feature_config="F7"
    )

    pipeline.fit(train_data)

    result = pipeline.transform(
        eval_data,
        include_rul=False
    )

    assert "RUL" not in result.columns

    assert "RUL_capped" not in result.columns


def test_no_target_leakage(train_data):

    pipeline = AdvancedPreprocessingPipeline(
        feature_config="F7"
    )

    pipeline.fit(train_data)

    forbidden = {
        "engine_id",
        "RUL",
        "RUL_capped",
        "observation_fraction",
        "observed_lifetime_fraction"
    }

    assert not forbidden.intersection(
        pipeline.get_model_features()
    )


# --------------------------------------------------
# End-to-end temporal leakage verification
# --------------------------------------------------

@pytest.mark.parametrize(
    "name",
    list(FEATURE_CONFIGS)
)
def test_pipeline_no_future_leakage(
    train_data,
    eval_data,
    name
):

    pipeline = AdvancedPreprocessingPipeline(
        feature_config=name
    )

    pipeline.fit(train_data)

    full = pipeline.transform(
        eval_data,
        include_rul=False
    )

    truncated_data = eval_data[
        eval_data["cycle"] <= 15
    ]

    truncated = pipeline.transform(
        truncated_data,
        include_rul=False
    )

    features = pipeline.get_model_features()

    expected = full[
        full["cycle"] <= 15
    ]

    np.testing.assert_allclose(
        expected[features].to_numpy(),
        truncated[features].to_numpy(),
        rtol=1e-7,
        atol=1e-7
    )


# --------------------------------------------------
# Engine age ablation
# --------------------------------------------------

def test_engine_age_ablation(train_data):

    pipeline = AdvancedPreprocessingPipeline(
        feature_config="F8"
    )

    result = pipeline.fit_transform(train_data)

    features = pipeline.get_model_features()

    assert "cycle" in result.columns

    assert "cycle_scaled" not in features

    assert "cycle" not in features


# --------------------------------------------------
# Input and output integrity
# --------------------------------------------------

def test_input_not_modified(train_data):

    original = train_data.copy(deep=True)

    pipeline = AdvancedPreprocessingPipeline(
        feature_config="F7"
    )

    pipeline.fit_transform(train_data)

    pd.testing.assert_frame_equal(
        train_data,
        original
    )


def test_missing_selected_sensor(
    train_data,
    eval_data
):

    pipeline = AdvancedPreprocessingPipeline()

    pipeline.fit(train_data)

    modified = eval_data.drop(
        columns=["sensor_2"]
    )

    with pytest.raises(ValueError):

        pipeline.transform(modified)


def test_finite_output(
    train_data,
    eval_data
):

    pipeline = AdvancedPreprocessingPipeline(
        feature_config="F7"
    )

    pipeline.fit(train_data)

    result = pipeline.transform(eval_data)

    assert np.isfinite(
        result[
            pipeline.get_model_features()
        ].to_numpy()
    ).all()


# --------------------------------------------------
# Serialization and restoration
# --------------------------------------------------

@pytest.mark.parametrize(
    "name",
    list(FEATURE_CONFIGS)
)
def test_save_and_load(
    train_data,
    eval_data,
    tmp_path,
    name
):

    pipeline = AdvancedPreprocessingPipeline(
        feature_config=name,
        rul_cap=175
    )

    pipeline.fit(train_data)

    expected = pipeline.transform(
        eval_data,
        include_rul=True
    )

    directory = tmp_path / name

    pipeline.save(directory)

    assert (
        directory / "scaler.joblib"
    ).exists()

    assert (
        directory / "preprocessing_config.json"
    ).exists()

    restored = (
        AdvancedPreprocessingPipeline.load(
            directory
        )
    )

    assert restored.is_fitted

    assert restored.rul_cap == 175

    assert restored.feature_config == (
        pipeline.feature_config
    )

    assert restored.get_model_features() == (
        pipeline.get_model_features()
    )

    actual = restored.transform(
        eval_data,
        include_rul=True
    )

    pd.testing.assert_frame_equal(
        actual,
        expected
    )


def test_invalid_artifact_version(
    train_data,
    tmp_path
):

    pipeline = AdvancedPreprocessingPipeline()

    pipeline.fit(train_data)

    pipeline.save(tmp_path)

    path = (
        tmp_path
        / "preprocessing_config.json"
    )

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    metadata["artifact_version"] = 999

    path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Unsupported artifact version"
    ):

        AdvancedPreprocessingPipeline.load(
            tmp_path
        )


def test_corrupted_feature_order(
    train_data,
    tmp_path
):

    pipeline = AdvancedPreprocessingPipeline()

    pipeline.fit(train_data)

    pipeline.save(tmp_path)

    path = (
        tmp_path
        / "preprocessing_config.json"
    )

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    metadata["feature_columns"].reverse()

    path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Scaler feature ordering mismatch"
    ):

        AdvancedPreprocessingPipeline.load(
            tmp_path
        )


def test_corrupted_model_schema(
    train_data,
    tmp_path
):

    pipeline = AdvancedPreprocessingPipeline()

    pipeline.fit(train_data)

    pipeline.save(tmp_path)

    path = (
        tmp_path
        / "preprocessing_config.json"
    )

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    metadata["model_features"].append(
        "invalid_feature"
    )

    path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="Saved model feature schema mismatch"
    ):

        AdvancedPreprocessingPipeline.load(
            tmp_path
        )
