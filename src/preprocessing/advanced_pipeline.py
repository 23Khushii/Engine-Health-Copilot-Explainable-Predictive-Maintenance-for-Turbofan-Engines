
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

from src.preprocessing.advanced_features import (
    FeatureConfig,
    get_feature_config,
    generate_advanced_features
)

from src.preprocessing.feature_engineering import (
    identify_constant_sensors,
    add_rul_labels
)


class AdvancedPreprocessingPipeline:

    ARTIFACT_VERSION = 1

    def __init__(
        self,
        feature_config="F0",
        rul_cap=125
    ):

        if isinstance(feature_config, str):

            feature_config = get_feature_config(
                feature_config
            )

        if not isinstance(
            feature_config,
            FeatureConfig
        ):

            raise TypeError(
                "Invalid feature configuration"
            )

        if (
            not np.isfinite(rul_cap)
            or rul_cap <= 0
        ):

            raise ValueError("Invalid RUL cap")

        self.feature_config = feature_config

        self.rul_cap = rul_cap

        self.constant_sensors = []

        self.selected_sensors = []

        self.feature_columns = []

        self.scaler = StandardScaler()

        self.is_fitted = False

    # ----------------------------------------------
    # Feature ordering
    # ----------------------------------------------

    def _generate_features(self, df):

        engineered, generated_features = (
            generate_advanced_features(
                df,
                self.selected_sensors,
                self.feature_config
            )
        )

        # Preserve the original preprocessing
        # feature ordering for F0.

        if self.feature_config == get_feature_config("F0"):

            ordered = ["cycle"]

            ordered.extend(self.selected_sensors)

            for sensor in self.selected_sensors:

                ordered.extend([
                    f"{sensor}_rolling_mean",
                    f"{sensor}_rolling_std",
                    f"{sensor}_diff"
                ])

            if set(ordered) != set(generated_features):

                raise ValueError(
                    "F0 feature schema mismatch"
                )

            generated_features = ordered

        forbidden = {
            "engine_id",
            "RUL",
            "RUL_capped",
            "observation_fraction",
            "observed_lifetime_fraction"
        }

        if forbidden.intersection(
            generated_features
        ):

            raise ValueError(
                "Target or metadata leakage"
            )

        return engineered, generated_features

    # ----------------------------------------------
    # Fit preprocessing
    # ----------------------------------------------

    def fit(self, train_df):

        self.is_fitted = False

        self.constant_sensors = (
            identify_constant_sensors(train_df)
        )

        from src.preprocessing.data_loader import (
            SENSOR_COLUMNS
        )

        self.selected_sensors = [

            sensor

            for sensor in SENSOR_COLUMNS

            if sensor not in self.constant_sensors
        ]

        if not self.selected_sensors:

            raise ValueError(
                "No nonconstant sensors available"
            )

        engineered, features = (
            self._generate_features(train_df)
        )

        self.feature_columns = features

        self.scaler = StandardScaler()

        self.scaler.fit(
            engineered[self.feature_columns]
        )

        self.is_fitted = True

        return self

    # ----------------------------------------------
    # Transform observations
    # ----------------------------------------------

    def transform(
        self,
        df,
        include_rul=False
    ):

        if not self.is_fitted:

            raise RuntimeError(
                "Pipeline must be fitted first"
            )

        data = df.copy()

        if include_rul:

            data = add_rul_labels(
                data,
                rul_cap=self.rul_cap
            )

        engineered, features = (
            self._generate_features(data)
        )

        if features != self.feature_columns:

            raise ValueError(
                "Feature schema mismatch"
            )

        scaled_values = self.scaler.transform(
            engineered[self.feature_columns]
        )

        scaled = pd.DataFrame(
            scaled_values,
            columns=self.feature_columns,
            index=engineered.index
        )

        if "cycle" in scaled.columns:

            scaled = scaled.rename(
                columns={
                    "cycle": "cycle_scaled"
                }
            )

        metadata = engineered[
            ["engine_id", "cycle"]
        ].copy()

        result = pd.concat(
            [metadata, scaled],
            axis=1
        )

        if include_rul:

            result["RUL"] = engineered["RUL"]

            result["RUL_capped"] = (
                engineered["RUL_capped"]
            )

        if not np.isfinite(
            result[
                self.get_model_features()
            ].to_numpy(dtype=float)
        ).all():

            raise ValueError(
                "Non-finite transformed features"
            )

        if result.columns.duplicated().any():

            raise ValueError(
                "Duplicate output columns"
            )

        return result

    # ----------------------------------------------
    # Fit and transform training data
    # ----------------------------------------------

    def fit_transform(self, train_df):

        self.fit(train_df)

        return self.transform(
            train_df,
            include_rul=True
        )

    # ----------------------------------------------
    # Retrieve model feature schema
    # ----------------------------------------------

    def get_model_features(self):

        if not self.is_fitted:

            raise RuntimeError(
                "Pipeline must be fitted first"
            )

        return [

            "cycle_scaled"
            if feature == "cycle"
            else feature

            for feature in self.feature_columns
        ]

    # ----------------------------------------------
    # Save artifacts
    # ----------------------------------------------

    def save(self, directory):

        if not self.is_fitted:

            raise RuntimeError(
                "Cannot save an unfitted pipeline"
            )

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        joblib.dump(
            self.scaler,
            directory / "scaler.joblib"
        )

        metadata = {

            "artifact_version": self.ARTIFACT_VERSION,

            "feature_config": (
                self.feature_config.to_dict()
            ),

            "rul_cap": self.rul_cap,

            "constant_sensors": (
                self.constant_sensors
            ),

            "selected_sensors": (
                self.selected_sensors
            ),

            "feature_columns": (
                self.feature_columns
            ),

            "model_features": (
                self.get_model_features()
            )
        }

        with open(
            directory / "preprocessing_config.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

        return directory

    # ----------------------------------------------
    # Restore saved artifacts
    # ----------------------------------------------

    @classmethod
    def load(cls, directory):

        directory = Path(directory)

        with open(
            directory / "preprocessing_config.json",
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        if (
            metadata["artifact_version"]
            != cls.ARTIFACT_VERSION
        ):

            raise ValueError(
                "Unsupported artifact version"
            )

        config_data = metadata[
            "feature_config"
        ].copy()

        # JSON stores tuples as lists.

        for key in [
            "rolling_windows",
            "ema_spans",
            "slope_windows",
            "min_max_windows"
        ]:

            config_data[key] = tuple(
                config_data[key]
            )

        config = FeatureConfig(
            **config_data
        )

        pipeline = cls(
            feature_config=config,
            rul_cap=metadata["rul_cap"]
        )

        pipeline.constant_sensors = (
            metadata["constant_sensors"]
        )

        pipeline.selected_sensors = (
            metadata["selected_sensors"]
        )

        pipeline.feature_columns = (
            metadata["feature_columns"]
        )

        pipeline.scaler = joblib.load(
            directory / "scaler.joblib"
        )

        if not isinstance(
            pipeline.scaler,
            StandardScaler
        ):

            raise TypeError(
                "Invalid scaler artifact"
            )

        if getattr(
            pipeline.scaler,
            "n_features_in_",
            None
        ) != len(pipeline.feature_columns):

            raise ValueError(
                "Scaler feature count mismatch"
            )

        if list(
            pipeline.scaler.feature_names_in_
        ) != pipeline.feature_columns:

            raise ValueError(
                "Scaler feature ordering mismatch"
            )

        pipeline.is_fitted = True

        if pipeline.get_model_features() != (
            metadata["model_features"]
        ):

            raise ValueError(
                "Saved model feature schema mismatch"
            )

        return pipeline


# --------------------------------------------------
# Real-dataset verification
# --------------------------------------------------

def run_pipeline_verification(subset="FD001"):

    from src.evaluation.cross_validation import (
        load_development_data,
        create_engine_folds,
        get_fold_data
    )

    from src.preprocessing.pipeline import (
        PreprocessingPipeline
    )

    from src.preprocessing.advanced_features import (
        FEATURE_CONFIGS
    )

    development = load_development_data(
        subset
    )

    folds = create_engine_folds(
        development,
        n_splits=5,
        random_state=42
    )

    train_df, eval_df = get_fold_data(
        development,
        folds[0]
    )

    print("\n--- Advanced Pipeline Verification ---")

    print(
        f"Training engines: "
        f"{train_df['engine_id'].nunique()}"
    )

    print(
        f"Evaluation engines: "
        f"{eval_df['engine_id'].nunique()}"
    )

    print(
        f"Training rows: {len(train_df)}"
    )

    print(
        f"Evaluation rows: {len(eval_df)}"
    )

    original = PreprocessingPipeline()

    original_train = original.fit_transform(
        train_df
    )

    original_eval = original.transform(
        eval_df,
        include_rul=True
    )

    for name in FEATURE_CONFIGS:

        pipeline = AdvancedPreprocessingPipeline(
            feature_config=name
        )

        processed_train = pipeline.fit_transform(
            train_df
        )

        scaler_mean_before = (
            pipeline.scaler.mean_.copy()
        )

        scaler_scale_before = (
            pipeline.scaler.scale_.copy()
        )

        processed_eval = pipeline.transform(
            eval_df,
            include_rul=True
        )

        features = pipeline.get_model_features()

        np.testing.assert_array_equal(
            pipeline.scaler.mean_,
            scaler_mean_before
        )

        np.testing.assert_array_equal(
            pipeline.scaler.scale_,
            scaler_scale_before
        )

        assert len(processed_train) == len(train_df)

        assert len(processed_eval) == len(eval_df)

        assert np.isfinite(
            processed_train[features].to_numpy()
        ).all()

        assert np.isfinite(
            processed_eval[features].to_numpy()
        ).all()

        if name == "F0":

            assert features == (
                original.get_model_features()
            )

            pd.testing.assert_frame_equal(
                processed_train,
                original_train,
                check_exact=False,
                rtol=1e-7,
                atol=1e-7
            )

            pd.testing.assert_frame_equal(
                processed_eval,
                original_eval,
                check_exact=False,
                rtol=1e-7,
                atol=1e-7
            )

            print(
                "\nF0 original pipeline "
                "equivalence: PASSED"
            )

        print(
            f"{name} | "
            f"Features: {len(features)} | "
            f"Train: {processed_train.shape} | "
            f"Evaluation: {processed_eval.shape} | "
            f"Scaler isolation: PASSED"
        )

    print(
        "\nAll advanced pipeline "
        "verification checks passed!"
    )


if __name__ == "__main__":

    run_pipeline_verification("FD001")
