
import time

import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from src.models.xgboost_model import DEFAULT_PARAMS

from src.models.rul_target_experiment import (
    prepare_target,
    clip_predictions,
)

from src.models.sample_weighting import (
    get_weighting_config,
    calculate_sample_weights,
    calculate_effective_sample_size,
    summarize_sample_weights,
)

from src.evaluation.metrics import (
    evaluate_model,
    generate_error_report,
)

from src.evaluation.cross_validation import (
    assign_rul_range,
)


# --------------------------------------------------
# Training data validation
# --------------------------------------------------

def validate_weighted_fold_data(fold_data):

    required_keys = {
        "fold_id",
        "inner_train",
        "inner_stop",
        "inner_features",
        "outer_train",
        "outer_eval",
        "outer_features",
    }

    missing = required_keys - set(fold_data)

    if missing:
        raise ValueError(
            f"Missing fold data keys: {sorted(missing)}"
        )

    forbidden_features = {
        "engine_id",
        "RUL",
        "RUL_capped",
        "observation_fraction",
        "observed_lifetime_fraction",
        "sample_weight",
        "Sample_Weight",
    }

    partitions = [
        ("inner_train", "inner_features"),
        ("inner_stop", "inner_features"),
        ("outer_train", "outer_features"),
        ("outer_eval", "outer_features"),
    ]

    for partition_name, feature_key in partitions:

        df = fold_data[partition_name]

        features = list(fold_data[feature_key])

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"{partition_name} must be a DataFrame."
            )

        if df.empty:
            raise ValueError(
                f"{partition_name} cannot be empty."
            )

        if not features:
            raise ValueError(
                "Model feature list cannot be empty."
            )

        if len(features) != len(set(features)):
            raise ValueError(
                "Duplicate model features detected."
            )

        leakage = forbidden_features.intersection(features)

        if leakage:
            raise ValueError(
                f"Forbidden features detected: {leakage}"
            )

        required_columns = set(features) | {
            "engine_id",
            "cycle",
            "RUL",
        }

        missing_columns = required_columns - set(df.columns)

        if missing_columns:
            raise ValueError(
                f"{partition_name} missing columns: "
                f"{sorted(missing_columns)}"
            )

        if df.duplicated(["engine_id", "cycle"]).any():
            raise ValueError(
                f"Duplicate observations in {partition_name}."
            )

        if not np.isfinite(
            df[features].to_numpy(dtype=np.float64)
        ).all():
            raise ValueError(
                f"Non-finite features in {partition_name}."
            )

        rul = df["RUL"].to_numpy(dtype=np.float64)

        if not np.isfinite(rul).all() or np.any(rul < 0):
            raise ValueError(
                f"Invalid RUL values in {partition_name}."
            )

    inner_train_ids = set(
        fold_data["inner_train"]["engine_id"]
    )

    inner_stop_ids = set(
        fold_data["inner_stop"]["engine_id"]
    )

    outer_train_ids = set(
        fold_data["outer_train"]["engine_id"]
    )

    outer_eval_ids = set(
        fold_data["outer_eval"]["engine_id"]
    )

    if inner_train_ids & inner_stop_ids:
        raise ValueError(
            "Inner training and stopping engines overlap."
        )

    if outer_train_ids & outer_eval_ids:
        raise ValueError(
            "Outer training and evaluation engines overlap."
        )

    if inner_train_ids | inner_stop_ids != outer_train_ids:
        raise ValueError(
            "Inner partitions do not match outer training engines."
        )

    for partition_name in ["inner_train", "inner_stop"]:

        inner_keys = fold_data[partition_name][
            ["engine_id", "cycle", "RUL"]
        ]

        outer_keys = fold_data["outer_train"][
            ["engine_id", "cycle", "RUL"]
        ]

        expected = outer_keys[
            outer_keys["engine_id"].isin(
                inner_keys["engine_id"]
            )
        ]

        pd.testing.assert_frame_equal(
            inner_keys.sort_values(
                ["engine_id", "cycle"]
            ).reset_index(drop=True),
            expected.sort_values(
                ["engine_id", "cycle"]
            ).reset_index(drop=True),
            check_dtype=False,
        )


# --------------------------------------------------
# Training parameter preparation
# --------------------------------------------------

def prepare_training_parameters(params=None):

    model_params = DEFAULT_PARAMS.copy()

    if params is not None:

        if not isinstance(params, dict):
            raise TypeError(
                "Model parameters must be a dictionary."
            )

        model_params.update(params)

    model_params["verbosity"] = 0

    if model_params.get("objective") != "reg:squarederror":
        raise ValueError(
            "Weighted experiment requires squared-error regression."
        )

    if model_params.get("eval_metric") != "rmse":
        raise ValueError(
            "Early stopping requires RMSE."
        )

    if model_params.get("device", "cpu") != "cpu":
        raise ValueError(
            "This experiment is configured for CPU training."
        )

    n_estimators = model_params.get("n_estimators")

    early_stopping_rounds = model_params.get(
        "early_stopping_rounds"
    )

    if (
        isinstance(n_estimators, bool)
        or not isinstance(n_estimators, int)
        or n_estimators <= 0
    ):
        raise ValueError(
            "n_estimators must be a positive integer."
        )

    if (
        isinstance(early_stopping_rounds, bool)
        or not isinstance(early_stopping_rounds, int)
        or not 0 < early_stopping_rounds < n_estimators
    ):
        raise ValueError(
            "Invalid early stopping configuration."
        )

    return model_params


# --------------------------------------------------
# Training sample weights
# --------------------------------------------------

def prepare_training_weights(
    df,
    weighting_config="W0"
):

    config = get_weighting_config(
        weighting_config
    )

    if "RUL" not in df.columns:
        raise ValueError(
            "Actual uncapped RUL is required."
        )

    weights = calculate_sample_weights(
        df["RUL"].to_numpy(),
        config,
    )

    if len(weights) != len(df):
        raise RuntimeError(
            "Training weights and observations do not match."
        )

    if config.normalize:

        np.testing.assert_allclose(
            weights.mean(),
            1.0,
            rtol=1e-12,
            atol=1e-12,
        )

    effective_size = calculate_effective_sample_size(
        weights
    )

    statistics = {
        "Number_of_Samples": int(len(weights)),
        "Minimum_Weight": float(weights.min()),
        "Maximum_Weight": float(weights.max()),
        "Mean_Weight": float(weights.mean()),
        "Total_Weight": float(weights.sum()),
        "Effective_Sample_Size": effective_size,
        "Effective_Sample_Size_Ratio": (
            effective_size / len(weights) * 100
        ),
    }

    return weights, statistics


# --------------------------------------------------
# Stage 1: inner training and early stopping
# --------------------------------------------------

def select_number_of_trees(
    fold_data,
    rul_cap,
    weighting_config="W0",
    params=None,
):

    config = get_weighting_config(
        weighting_config
    )

    model_params = prepare_training_parameters(
        params
    )

    inner_train = fold_data["inner_train"]

    inner_stop = fold_data["inner_stop"]

    features = fold_data["inner_features"]

    X_train = inner_train[features]

    X_stop = inner_stop[features]

    y_train = prepare_target(
        inner_train["RUL"].to_numpy(),
        rul_cap,
    )

    y_stop = prepare_target(
        inner_stop["RUL"].to_numpy(),
        rul_cap,
    )

    train_weights, weight_stats = (
        prepare_training_weights(
            inner_train,
            config,
        )
    )

    model = XGBRegressor(
        **model_params
    )

    fit_kwargs = {
        "eval_set": [(X_stop, y_stop)],
        "verbose": False,
    }

    # Preserve the original unweighted W0 baseline.
    if not np.all(train_weights == 1.0):

        fit_kwargs["sample_weight"] = train_weights

    # Keep early stopping unweighted so that tree
    # selection continues to consider overall RMSE.
    model.fit(
        X_train,
        y_train,
        **fit_kwargs,
    )

    number_of_trees = int(
        model.best_iteration + 1
    )

    if not (
        1 <= number_of_trees
        <= model_params["n_estimators"]
    ):
        raise RuntimeError(
            "Invalid number of selected trees."
        )

    best_score = float(
        model.best_score
    )

    if not np.isfinite(best_score):
        raise RuntimeError(
            "Non-finite early stopping score."
        )

    return (
        number_of_trees,
        best_score,
        weight_stats,
    )


# --------------------------------------------------
# Stage 2: outer training
# --------------------------------------------------

def fit_weighted_outer_model(
    fold_data,
    rul_cap,
    number_of_trees,
    weighting_config="W0",
    params=None,
):

    config = get_weighting_config(
        weighting_config
    )

    model_params = prepare_training_parameters(
        params
    )

    if (
        isinstance(number_of_trees, bool)
        or not isinstance(
            number_of_trees,
            (int, np.integer)
        )
        or not 1 <= number_of_trees
        <= model_params["n_estimators"]
    ):
        raise ValueError(
            "Invalid number of trees."
        )

    model_params.pop(
        "early_stopping_rounds",
        None,
    )

    model_params["n_estimators"] = int(
        number_of_trees
    )

    outer_train = fold_data["outer_train"]

    features = fold_data["outer_features"]

    X_train = outer_train[features]

    y_train = prepare_target(
        outer_train["RUL"].to_numpy(),
        rul_cap,
    )

    train_weights, weight_stats = (
        prepare_training_weights(
            outer_train,
            config,
        )
    )

    model = XGBRegressor(
        **model_params
    )

    fit_kwargs = {
        "verbose": False,
    }

    if not np.all(train_weights == 1.0):

        fit_kwargs["sample_weight"] = train_weights

    model.fit(
        X_train,
        y_train,
        **fit_kwargs,
    )

    return model, weight_stats


# --------------------------------------------------
# Stage 3: outer evaluation
# --------------------------------------------------

def evaluate_weighted_model(
    model,
    fold_data,
    rul_cap,
):

    outer_eval = fold_data["outer_eval"]

    features = fold_data["outer_features"]

    X_eval = outer_eval[features]

    actual_rul = outer_eval[
        "RUL"
    ].to_numpy(dtype=np.float64)

    raw_predictions = np.asarray(
        model.predict(X_eval),
        dtype=np.float64,
    )

    if raw_predictions.shape != actual_rul.shape:
        raise RuntimeError(
            "Prediction dimensions do not match actual RUL."
        )

    predictions = clip_predictions(
        raw_predictions,
        rul_cap,
    )

    metrics = evaluate_model(
        actual_rul,
        predictions,
    )

    report = generate_error_report(
        actual_rul,
        predictions,
    )

    report.insert(
        0,
        "engine_id",
        outer_eval["engine_id"].to_numpy(),
    )

    report.insert(
        1,
        "cycle",
        outer_eval["cycle"].to_numpy(),
    )

    report["Raw_Predicted_RUL"] = raw_predictions

    report["RUL_Range"] = report[
        "Actual_RUL"
    ].apply(assign_rul_range)

    return metrics, report


# --------------------------------------------------
# Complete weighted fold training
# --------------------------------------------------

def train_weighted_experiment_fold(
    fold_data,
    rul_cap,
    weighting_config="W0",
    params=None,
):

    validate_weighted_fold_data(
        fold_data
    )

    config = get_weighting_config(
        weighting_config
    )

    model_params = prepare_training_parameters(
        params
    )

    start_time = time.perf_counter()

    (
        number_of_trees,
        inner_stopping_rmse,
        inner_weight_stats,
    ) = select_number_of_trees(
        fold_data=fold_data,
        rul_cap=rul_cap,
        weighting_config=config,
        params=model_params,
    )

    model, outer_weight_stats = (
        fit_weighted_outer_model(
            fold_data=fold_data,
            rul_cap=rul_cap,
            number_of_trees=number_of_trees,
            weighting_config=config,
            params=model_params,
        )
    )

    training_time = (
        time.perf_counter() - start_time
    )

    metrics, report = evaluate_weighted_model(
        model=model,
        fold_data=fold_data,
        rul_cap=rul_cap,
    )

    cap_name = (
        f"Cap{rul_cap}"
        if rul_cap is not None
        else "Uncapped"
    )

    experiment_name = (
        f"{config.name}_{cap_name}"
    )

    results = {
        "Experiment": experiment_name,
        "Weighting_Config": config.name,
        "Fold": int(fold_data["fold_id"]),
        "RUL_Cap": (
            rul_cap
            if rul_cap is not None
            else "None"
        ),
        "Number_of_Trees": number_of_trees,
        "Number_of_Features": len(
            fold_data["outer_features"]
        ),
        "Training_Time_Seconds": training_time,
        "Inner_Stopping_RMSE": inner_stopping_rmse,
        "Inner_Effective_Sample_Size": (
            inner_weight_stats[
                "Effective_Sample_Size"
            ]
        ),
        "Inner_ESS_Ratio": (
            inner_weight_stats[
                "Effective_Sample_Size_Ratio"
            ]
        ),
        "Outer_Effective_Sample_Size": (
            outer_weight_stats[
                "Effective_Sample_Size"
            ]
        ),
        "Outer_ESS_Ratio": (
            outer_weight_stats[
                "Effective_Sample_Size_Ratio"
            ]
        ),
        "Outer_Minimum_Weight": (
            outer_weight_stats[
                "Minimum_Weight"
            ]
        ),
        "Outer_Maximum_Weight": (
            outer_weight_stats[
                "Maximum_Weight"
            ]
        ),
        **metrics,
    }

    report["Fold"] = int(
        fold_data["fold_id"]
    )

    report["Experiment"] = experiment_name

    report["Weighting_Config"] = config.name

    report["RUL_Cap"] = results["RUL_Cap"]

    weight_summary = summarize_sample_weights(
        fold_data["outer_train"]["RUL"].to_numpy(),
        config,
    )

    weight_summary["Fold"] = int(
        fold_data["fold_id"]
    )

    weight_summary["Experiment"] = experiment_name

    return results, report, weight_summary


# --------------------------------------------------
# Real-data smoke test
# --------------------------------------------------

def run_weighted_training_verification():

    from src.evaluation.cross_validation import (
        load_development_data,
    )

    from src.models.rul_target_experiment import (
        load_cv_plan,
        train_experiment_fold,
    )

    from src.models.feature_experiment import (
        prepare_feature_fold,
    )

    development_df = load_development_data(
        "FD001"
    )

    cv_config = load_cv_plan(
        "FD001"
    )

    fold = cv_config["folds"][0]

    print("\n--- Weighted XGBoost Verification ---")

    print("\nPreparing F5 fold data...")

    fold_data = prepare_feature_fold(
        development_df,
        fold,
        cv_config,
        "F5",
    )

    validate_weighted_fold_data(
        fold_data
    )

    print(
        f"Fold: {fold_data['fold_id']}"
    )

    print(
        f"Model features: "
        f"{len(fold_data['outer_features'])}"
    )

    print(
        f"Inner training rows: "
        f"{len(fold_data['inner_train'])}"
    )

    print(
        f"Inner stopping rows: "
        f"{len(fold_data['inner_stop'])}"
    )

    print(
        f"Outer training rows: "
        f"{len(fold_data['outer_train'])}"
    )

    print(
        f"Outer evaluation rows: "
        f"{len(fold_data['outer_eval'])}"
    )

    # Reproduce the existing unweighted training
    # implementation on exactly the same fold.
    print("\nTraining original reference model...")

    reference_results, reference_report = (
        train_experiment_fold(
            fold_data,
            175,
        )
    )

    all_results = []

    for name in ["W0", "W2", "W4"]:

        print(f"\nTraining {name}...")

        results, report, weight_summary = (
            train_weighted_experiment_fold(
                fold_data=fold_data,
                rul_cap=175,
                weighting_config=name,
            )
        )

        if name == "W0":

            np.testing.assert_allclose(
                results["RMSE"],
                reference_results["RMSE"],
                rtol=1e-6,
                atol=1e-6,
            )

            np.testing.assert_allclose(
                report["Predicted_RUL"],
                reference_report["Predicted_RUL"],
                rtol=1e-6,
                atol=1e-6,
            )

            assert (
                results["Number_of_Trees"]
                == reference_results["Number_of_Trees"]
            )

            print(
                "W0 reference reproduction: PASSED"
            )

        np.testing.assert_array_equal(
            report["Actual_RUL"],
            reference_report["Actual_RUL"],
        )

        np.testing.assert_array_equal(
            report[["engine_id", "cycle"]],
            reference_report[["engine_id", "cycle"]],
        )

        assert np.isfinite(
            report["Predicted_RUL"]
        ).all()

        assert (
            report["Predicted_RUL"] >= 0
        ).all()

        assert (
            report["Predicted_RUL"] <= 175
        ).all()

        np.testing.assert_allclose(
            weight_summary["Weight_Percentage"].sum(),
            100.0,
        )

        critical = report[
            report["Actual_RUL"] <= 25
        ]

        critical_rmse = (
            float(
                np.sqrt(
                    np.mean(
                        (
                            critical["Predicted_RUL"]
                            - critical["Actual_RUL"]
                        ) ** 2
                    )
                )
            )
            if not critical.empty
            else np.nan
        )

        results["Critical_RMSE"] = critical_rmse

        print(
            f"RMSE: {results['RMSE']:.6f}"
        )

        print(
            f"MAE: {results['MAE']:.6f}"
        )

        print(
            f"Mean NASA Score: "
            f"{results['Mean_NASA_Score']:.6f}"
        )

        print(
            f"Critical RMSE: {critical_rmse:.6f}"
        )

        print(
            f"Number of trees: "
            f"{results['Number_of_Trees']}"
        )

        print(
            f"Outer ESS ratio: "
            f"{results['Outer_ESS_Ratio']:.2f}%"
        )

        print(
            f"Training time: "
            f"{results['Training_Time_Seconds']:.2f}s"
        )

        all_results.append(results)

    comparison = pd.DataFrame(
        all_results
    )

    columns = [
        "Weighting_Config",
        "RMSE",
        "MAE",
        "Mean_NASA_Score",
        "Critical_RMSE",
        "Number_of_Trees",
        "Outer_ESS_Ratio",
        "Training_Time_Seconds",
    ]

    print("\n--- Verification Comparison ---")

    print(
        comparison[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}",
        )
    )

    print(
        "\nAll weighted training verification checks passed."
    )

    return comparison


if __name__ == "__main__":

    run_weighted_training_verification()
