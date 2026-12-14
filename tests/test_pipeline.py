
import numpy as np
import pandas as pd
import pytest

from src.preprocessing.pipeline import (
    PreprocessingPipeline
)


def test_pipeline_fit(sample_data):

    pipeline = PreprocessingPipeline()

    pipeline.fit(sample_data)

    assert pipeline.is_fitted

    assert "sensor_1" in pipeline.constant_sensors

    assert "sensor_1" not in pipeline.selected_sensors


def test_pipeline_transform(sample_data):

    pipeline = PreprocessingPipeline()

    processed = pipeline.fit_transform(
        sample_data
    )

    assert len(processed) == len(sample_data)

    assert "RUL" in processed.columns

    assert "RUL_capped" in processed.columns

    assert processed.isnull().sum().sum() == 0

    assert np.isfinite(
        processed.to_numpy()
    ).all()


def test_unfitted_pipeline(sample_data):

    pipeline = PreprocessingPipeline()

    with pytest.raises(RuntimeError):

        pipeline.transform(sample_data)


def test_feature_normalization(sample_data):

    pipeline = PreprocessingPipeline()

    processed = pipeline.fit_transform(
        sample_data
    )

    features = pipeline.get_model_features()

    means = processed[features].mean()

    assert np.allclose(
        means.to_numpy(),
        0,
        atol=1e-6
    )


def test_scaler_not_refitted(sample_data):

    pipeline = PreprocessingPipeline()

    pipeline.fit(sample_data)

    original_mean = pipeline.scaler.mean_.copy()

    original_scale = pipeline.scaler.scale_.copy()

    new_data = sample_data.copy()

    new_data["sensor_2"] += 1000

    pipeline.transform(new_data)

    np.testing.assert_array_equal(
        original_mean,
        pipeline.scaler.mean_
    )

    np.testing.assert_array_equal(
        original_scale,
        pipeline.scaler.scale_
    )


def test_inference_without_labels(sample_data):

    pipeline = PreprocessingPipeline()

    pipeline.fit(sample_data)

    processed = pipeline.transform(
        sample_data,
        include_rul=False
    )

    assert "RUL" not in processed.columns

    assert "RUL_capped" not in processed.columns


def test_model_feature_schema(sample_data):

    pipeline = PreprocessingPipeline()

    processed = pipeline.fit_transform(
        sample_data
    )

    features = pipeline.get_model_features()

    assert set(features).issubset(
        processed.columns
    )

    assert "engine_id" not in features

    assert "cycle" not in features

    assert "RUL" not in features

    assert "RUL_capped" not in features

    assert "cycle_scaled" in features

    assert len(features) == len(set(features))


def test_pipeline_save_and_load(
    sample_data,
    tmp_path
):

    pipeline = PreprocessingPipeline()

    pipeline.fit(sample_data)

    original = pipeline.transform(sample_data)

    pipeline.save(tmp_path)

    restored = PreprocessingPipeline.load(
        tmp_path
    )

    restored_output = restored.transform(
        sample_data
    )

    pd.testing.assert_frame_equal(
        original,
        restored_output
    )

    assert (
        pipeline.get_model_features()
        == restored.get_model_features()
    )
