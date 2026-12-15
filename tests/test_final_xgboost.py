
import copy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.models import final_xgboost as final

from src.preprocessing.data_loader import COLUMNS


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def config():

    return final.load_final_config()


@pytest.fixture
def synthetic_training_data():

    rng = np.random.default_rng(42)

    rows = []

    for engine_id in range(1, 5):

        for cycle in range(1, 21):

            settings = [0.0, 0.0, 100.0]

            sensors = [
                float(
                    sensor_id
                    + engine_id * 0.1
                    + cycle * 0.02
                    + rng.normal(0, 0.01)
                )
                for sensor_id in range(1, 22)
            ]

            # Reproduce the six constant FD001 sensors.
            for sensor_id in [1, 5, 10, 16, 18, 19]:

                sensors[sensor_id - 1] = float(
                    sensor_id
                )

            rows.append(
                [
                    engine_id,
                    cycle,
                    *settings,
                    *sensors,
                ]
            )

    return pd.DataFrame(
        rows,
        columns=COLUMNS,
    )


@pytest.fixture
def source_fold_file(
    tmp_path,
    monkeypatch,
):

    monkeypatch.setattr(
        final,
        "REFINEMENT_REPORT_DIR",
        tmp_path,
    )

    directory = (
        tmp_path
        / "trials"
        / "trial_00031"
    )

    directory.mkdir(
        parents=True
    )

    path = directory / "fold_metrics.csv"

    df = pd.DataFrame({
        "Fold": [1, 2, 3, 4, 5],
        "Number_of_Trees": [
            1534, 922, 1088, 2135, 1235
        ],
        "RMSE": [
            30.0, 32.0, 35.0, 29.0, 34.0
        ],
    })

    df.to_csv(
        path,
        index=False,
    )

    return path


# --------------------------------------------------
# Configuration tests
# --------------------------------------------------

def test_load_final_config(config):

    assert config["experiment"]["subset"] == "FD001"

    assert config["selection"]["source_trial"] == 31

    assert config["preprocessing"]["feature_config"] == "F5"

    assert config["preprocessing"]["rul_cap"] == 175

    assert config["sample_weighting"]["enabled"] is False


@pytest.mark.parametrize(
    "section",
    [
        "experiment",
        "selection",
        "preprocessing",
        "sample_weighting",
        "model",
        "training",
        "prediction",
        "evaluation",
        "reference_metrics",
        "artifacts",
    ],
)
def test_missing_config_section(
    config,
    section,
):

    invalid = copy.deepcopy(config)

    del invalid[section]

    with pytest.raises(ValueError):

        final.validate_final_config(invalid)


@pytest.mark.parametrize(
    "path,value",
    [
        (("experiment", "subset"), "FD002"),
        (("selection", "source_trial"), 29),
        (("selection", "candidate"), "B1_W0"),
        (("preprocessing", "feature_config"), "F7"),
        (("preprocessing", "expected_number_of_features"), 75),
        (("preprocessing", "rul_cap"), 125),
        (("sample_weighting", "configuration"), "W2"),
        (("sample_weighting", "enabled"), True),
        (("model", "objective"), "reg:absoluteerror"),
        (("model", "eval_metric"), "mae"),
        (("model", "device"), "cuda"),
        (("model", "n_estimators"), 100),
        (("model", "early_stopping_rounds"), 20),
        (("model", "random_state"), 99),
        (("prediction", "minimum_rul"), -1),
        (("prediction", "maximum_rul"), 200),
        (("prediction", "clip_predictions"), False),
        (("evaluation", "official_test_evaluation"), True),
        (
            ("training", "tree_selection", "aggregation"),
            "mean",
        ),
        (
            ("training", "tree_selection", "number_of_folds"),
            4,
        ),
        (
            ("training", "tree_selection", "method"),
            "random_split",
        ),
        (
            (
                "training",
                "tree_selection",
                "use_development_engines_only",
            ),
            False,
        ),
        (
            (
                "training",
                "final_fit",
                "use_all_training_engines",
            ),
            False,
        ),
        (
            ("training", "final_fit", "early_stopping"),
            True,
        ),
        (
            ("training", "final_fit", "refit_preprocessing"),
            False,
        ),
    ],
)
def test_invalid_config_values(
    config,
    path,
    value,
):

    invalid = copy.deepcopy(config)

    target = invalid

    for key in path[:-1]:

        target = target[key]

    target[path[-1]] = value

    with pytest.raises(ValueError):

        final.validate_final_config(invalid)


def test_missing_config_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        final.load_final_config(
            tmp_path / "missing.yaml"
        )


def test_invalid_yaml_structure(tmp_path):

    path = tmp_path / "invalid.yaml"

    path.write_text(
        "- item1\n- item2\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        final.load_final_config(path)


# --------------------------------------------------
# Hashing and artifact utility tests
# --------------------------------------------------

def test_file_hash(tmp_path):

    path = tmp_path / "sample.txt"

    content = b"Engine Health Copilot"

    path.write_bytes(content)

    expected = hashlib.sha256(
        content
    ).hexdigest()

    assert final.calculate_file_hash(path) == expected


def test_file_hash_changes(tmp_path):

    path = tmp_path / "sample.txt"

    path.write_bytes(b"first")

    first = final.calculate_file_hash(path)

    path.write_bytes(b"second")

    second = final.calculate_file_hash(path)

    assert first != second


def test_dataframe_hash_reproducibility(
    synthetic_training_data,
):

    df = synthetic_training_data

    assert (
        final.calculate_dataframe_hash(df)
        == final.calculate_dataframe_hash(df.copy())
    )


def test_dataframe_hash_value_change(
    synthetic_training_data,
):

    modified = synthetic_training_data.copy()

    modified.loc[0, "sensor_2"] += 1

    assert (
        final.calculate_dataframe_hash(modified)
        != final.calculate_dataframe_hash(
            synthetic_training_data
        )
    )


def test_dataframe_hash_row_order(
    synthetic_training_data,
):

    shuffled = synthetic_training_data.iloc[
        ::-1
    ].reset_index(drop=True)

    assert (
        final.calculate_dataframe_hash(shuffled)
        != final.calculate_dataframe_hash(
            synthetic_training_data
        )
    )


def test_dataframe_hash_column_order(
    synthetic_training_data,
):

    reordered = synthetic_training_data[
        list(reversed(synthetic_training_data.columns))
    ]

    assert (
        final.calculate_dataframe_hash(reordered)
        != final.calculate_dataframe_hash(
            synthetic_training_data
        )
    )


def test_save_json(tmp_path):

    path = (
        tmp_path
        / "nested"
        / "metadata.json"
    )

    data = {
        "number": np.int64(1235),
        "value": np.float64(1.25),
        "valid": True,
    }

    final.save_json(data, path)

    result = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert result == {
        "number": 1235,
        "value": 1.25,
        "valid": True,
    }

    assert not path.with_suffix(
        ".json.tmp"
    ).exists()


def test_save_json_overwrite(tmp_path):

    path = tmp_path / "metadata.json"

    final.save_json({"version": 1}, path)

    final.save_json({"version": 2}, path)

    assert json.loads(
        path.read_text(encoding="utf-8")
    ) == {"version": 2}


def test_resolve_relative_path():

    path = final.resolve_project_path(
        "configs/xgboost_final.yaml"
    )

    assert path == final.CONFIG_PATH.resolve()


def test_resolve_absolute_path(tmp_path):

    assert (
        final.resolve_project_path(tmp_path)
        == tmp_path.resolve()
    )


# --------------------------------------------------
# Tree selection tests
# --------------------------------------------------

def test_select_final_tree_count(
    config,
    source_fold_file,
):

    count, metrics, summary = (
        final.select_final_tree_count(
            config,
            [1, 2, 3, 4, 5],
        )
    )

    assert count == 1235

    assert len(metrics) == 5

    assert summary["median_trees"] == 1235

    assert summary["mean_trees"] == pytest.approx(
        1382.8
    )

    assert summary["minimum_trees"] == 922

    assert summary["maximum_trees"] == 2135


def test_tree_selection_order_independence(
    config,
    source_fold_file,
):

    df = pd.read_csv(source_fold_file)

    df = df.sample(
        frac=1,
        random_state=42,
    )

    df.to_csv(
        source_fold_file,
        index=False,
    )

    count, metrics, _ = (
        final.select_final_tree_count(
            config,
            [1, 2, 3, 4, 5],
        )
    )

    assert count == 1235

    assert metrics["Fold"].tolist() == [
        1, 2, 3, 4, 5
    ]


@pytest.mark.parametrize(
    "invalid_count",
    [
        0,
        -1,
        3001,
        100.5,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_invalid_tree_counts(
    config,
    source_fold_file,
    invalid_count,
):

    df = pd.read_csv(source_fold_file)

    df["Number_of_Trees"] = (
        df["Number_of_Trees"].astype(float)
    )

    df.loc[0, "Number_of_Trees"] = invalid_count

    df.to_csv(
        source_fold_file,
        index=False,
    )

    with pytest.raises(ValueError):

        final.select_final_tree_count(
            config,
            [1, 2, 3, 4, 5],
        )


def test_duplicate_folds(
    config,
    source_fold_file,
):

    df = pd.read_csv(source_fold_file)

    df.loc[1, "Fold"] = 1

    df.to_csv(
        source_fold_file,
        index=False,
    )

    with pytest.raises(ValueError):

        final.select_final_tree_count(
            config,
            [1, 2, 3, 4, 5],
        )


def test_missing_fold(
    config,
    source_fold_file,
):

    df = pd.read_csv(source_fold_file)

    df.iloc[:-1].to_csv(
        source_fold_file,
        index=False,
    )

    with pytest.raises(ValueError):

        final.select_final_tree_count(
            config,
            [1, 2, 3, 4, 5],
        )


def test_unexpected_fold_id(
    config,
    source_fold_file,
):

    df = pd.read_csv(source_fold_file)

    df.loc[4, "Fold"] = 6

    df.to_csv(
        source_fold_file,
        index=False,
    )

    with pytest.raises(ValueError):

        final.select_final_tree_count(
            config,
            [1, 2, 3, 4, 5],
        )


def test_missing_tree_metrics_column(
    config,
    source_fold_file,
):

    df = pd.read_csv(source_fold_file)

    df.drop(
        columns=["Number_of_Trees"]
    ).to_csv(
        source_fold_file,
        index=False,
    )

    with pytest.raises(ValueError):

        final.select_final_tree_count(
            config,
            [1, 2, 3, 4, 5],
        )


def test_missing_fold_metrics_file(
    config,
    tmp_path,
    monkeypatch,
):

    monkeypatch.setattr(
        final,
        "REFINEMENT_REPORT_DIR",
        tmp_path,
    )

    with pytest.raises(FileNotFoundError):

        final.select_final_tree_count(
            config,
            [1, 2, 3, 4, 5],
        )


# --------------------------------------------------
# Full training dataset validation tests
# --------------------------------------------------

def test_empty_training_dataset():

    with pytest.raises(ValueError):

        final.validate_full_training_data(
            pd.DataFrame(),
            [],
        )


def test_invalid_training_dataset_type():

    with pytest.raises(TypeError):

        final.validate_full_training_data(
            [],
            [],
        )


def test_missing_training_columns(
    synthetic_training_data,
):

    invalid = synthetic_training_data.drop(
        columns=["cycle"]
    )

    with pytest.raises(ValueError):

        final.validate_full_training_data(
            invalid,
            [1],
        )


def test_duplicate_training_observations(
    synthetic_training_data,
):

    invalid = pd.concat(
        [
            synthetic_training_data,
            synthetic_training_data.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError):

        final.validate_full_training_data(
            invalid,
            [1],
        )


def test_nonfinite_training_data(
    synthetic_training_data,
):

    invalid = synthetic_training_data.copy()

    invalid.loc[0, "sensor_2"] = np.inf

    with pytest.raises(ValueError):

        final.validate_full_training_data(
            invalid,
            [1],
        )


def test_unexpected_training_engine_count(
    synthetic_training_data,
):

    with pytest.raises(
        ValueError,
        match="100 FD001 training engines",
    ):

        final.validate_full_training_data(
            synthetic_training_data,
            [1],
        )


@pytest.fixture
def full_size_training_keys():

    # Synthetic keys with the exact FD001
    # training engine and observation counts.

    rows = []

    for engine_id in range(1, 101):

        lifetime = (
            207 if engine_id <= 31 else 206
        )

        for cycle in range(1, lifetime + 1):

            rows.append(
                (engine_id, cycle)
            )

    return pd.DataFrame(
        rows,
        columns=["engine_id", "cycle"],
    )


def test_full_size_training_validation(
    full_size_training_keys,
):

    result = final.validate_full_training_data(
        full_size_training_keys,
        list(range(1, 81)),
    )

    assert result["number_of_engines"] == 100

    assert result["number_of_observations"] == 20631

    assert result["development_engines"] == 80

    assert result["additional_training_engines"] == 20


def test_invalid_training_observation_count(
    full_size_training_keys,
):

    with pytest.raises(ValueError):

        final.validate_full_training_data(
            full_size_training_keys.iloc[:-1],
            list(range(1, 81)),
        )


def test_missing_development_engine(
    full_size_training_keys,
):

    with pytest.raises(ValueError):

        final.validate_full_training_data(
            full_size_training_keys,
            [101],
        )


def test_incomplete_training_history(
    full_size_training_keys,
):

    invalid = full_size_training_keys.copy()

    invalid.loc[0, "cycle"] = 1000

    with pytest.raises(
        ValueError,
        match="Incomplete cycle history",
    ):

        final.validate_full_training_data(
            invalid,
            list(range(1, 81)),
        )


# --------------------------------------------------
# Preprocessing tests
# --------------------------------------------------

def test_prepare_final_training_data(
    config,
    synthetic_training_data,
):

    pipeline, processed, X, y = (
        final.prepare_final_training_data(
            synthetic_training_data,
            config,
        )
    )

    assert X.shape == (80, 76)

    assert y.shape == (80,)

    assert len(processed) == 80

    assert pipeline.rul_cap == 175

    assert np.isfinite(X.to_numpy()).all()

    assert np.isfinite(y).all()

    assert y.min() == 0

    assert y.max() == 19


def test_training_features_no_leakage(
    config,
    synthetic_training_data,
):

    _, _, X, _ = (
        final.prepare_final_training_data(
            synthetic_training_data,
            config,
        )
    )

    forbidden = {
        "engine_id",
        "RUL",
        "RUL_capped",
        "observation_fraction",
        "observed_lifetime_fraction",
        "sample_weight",
        "Sample_Weight",
    }

    assert not forbidden.intersection(
        X.columns
    )


def test_preprocessing_input_not_modified(
    config,
    synthetic_training_data,
):

    original = synthetic_training_data.copy(
        deep=True
    )

    final.prepare_final_training_data(
        synthetic_training_data,
        config,
    )

    pd.testing.assert_frame_equal(
        synthetic_training_data,
        original,
    )


def test_preprocessing_wrong_feature_count(
    config,
    synthetic_training_data,
):

    config["preprocessing"][
        "expected_number_of_features"
    ] = 999

    with pytest.raises(RuntimeError):

        final.prepare_final_training_data(
            synthetic_training_data,
            config,
        )


def test_training_target_correctness(
    config,
    synthetic_training_data,
):

    _, processed, _, y = (
        final.prepare_final_training_data(
            synthetic_training_data,
            config,
        )
    )

    expected = (
        20 - processed["cycle"].to_numpy()
    )

    np.testing.assert_array_equal(
        y,
        expected,
    )


# --------------------------------------------------
# Actual small-model training tests
# --------------------------------------------------

@pytest.fixture
def trained_small_model(
    config,
    synthetic_training_data,
):

    _, _, X, y = (
        final.prepare_final_training_data(
            synthetic_training_data,
            config,
        )
    )

    small_config = copy.deepcopy(config)

    small_config["model"].update({
        "n_jobs": 1,
        "max_depth": 2,
        "min_child_weight": 1,
        "gamma": 0,
    })

    model, params, runtime = (
        final.train_final_model(
            X,
            y,
            small_config,
            number_of_trees=5,
        )
    )

    return model, params, runtime, X, y


def test_actual_final_training(
    trained_small_model,
):

    model, params, runtime, X, _ = (
        trained_small_model
    )

    assert (
        model.get_booster().num_boosted_rounds()
        == 5
    )

    assert params["n_estimators"] == 5

    assert "early_stopping_rounds" not in params

    assert runtime >= 0

    assert model.get_booster().feature_names == (
        list(X.columns)
    )


@pytest.mark.parametrize(
    "invalid_trees",
    [
        0,
        -1,
        3001,
        1.5,
        True,
        False,
        "10",
        None,
    ],
)
def test_invalid_final_tree_count(
    config,
    invalid_trees,
):

    with pytest.raises(ValueError):

        final.train_final_model(
            None,
            None,
            config,
            invalid_trees,
        )


def test_training_prediction_checks(
    trained_small_model,
):

    model, _, _, X, _ = (
        trained_small_model
    )

    result = final.verify_training_predictions(
        model,
        X,
        rul_cap=175,
    )

    assert result["number_of_predictions"] == len(X)

    assert result["all_predictions_finite"] is True

    assert result["prediction_bounds_verified"] is True

    assert result["minimum_prediction"] >= 0

    assert result["maximum_prediction"] <= 175


# --------------------------------------------------
# Prediction edge cases
# --------------------------------------------------

class DummyModel:

    def __init__(self, predictions):

        self.predictions = predictions

    def predict(self, X):

        return self.predictions


def test_prediction_clipping():

    X = pd.DataFrame({
        "feature": [1, 2, 3]
    })

    model = DummyModel(
        [-10, 80, 200]
    )

    result = final.verify_training_predictions(
        model,
        X,
        rul_cap=175,
    )

    assert result["minimum_prediction"] == 0

    assert result["maximum_prediction"] == 175

    assert result["mean_prediction"] == (
        pytest.approx(85)
    )


@pytest.mark.parametrize(
    "predictions",
    [
        [np.nan, 1, 2],
        [np.inf, 1, 2],
        [-np.inf, 1, 2],
        [1, 2],
        [[1], [2], [3]],
    ],
)
def test_invalid_training_predictions(
    predictions,
):

    X = pd.DataFrame({
        "feature": [1, 2, 3]
    })

    model = DummyModel(predictions)

    with pytest.raises(RuntimeError):

        final.verify_training_predictions(
            model,
            X,
            rul_cap=175,
        )
