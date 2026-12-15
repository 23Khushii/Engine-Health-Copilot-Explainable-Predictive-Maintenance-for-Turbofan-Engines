
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.preprocessing.advanced_features import (
    FEATURE_CONFIGS
)

from src.preprocessing.advanced_pipeline import (
    AdvancedPreprocessingPipeline
)

from src.evaluation.cross_validation import (
    load_development_data,
    get_fold_data,
    validate_engine_folds,
    create_evaluation_points
)

from src.evaluation.metrics import (
    evaluate_model
)

from src.models.rul_target_experiment import (
    load_cv_plan,
    create_inner_split,
    select_evaluation_rows,
    train_experiment_fold,
    summarize_experiments,
    summarize_rul_ranges
)


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42

RUL_CAPS = (100, 125, 175)

FEATURE_NAMES = tuple(FEATURE_CONFIGS.keys())


# --------------------------------------------------
# Prepare fold-specific advanced features
# --------------------------------------------------

def prepare_feature_fold(
    development_df,
    fold,
    cv_config,
    feature_name
):

    fold_id = fold["fold_id"]

    outer_train, outer_eval = get_fold_data(
        development_df,
        fold
    )

    inner_train, inner_stop = create_inner_split(
        outer_train,
        random_state=RANDOM_STATE + fold_id
    )

    # Fit preprocessing independently on
    # inner training engines.

    inner_pipeline = AdvancedPreprocessingPipeline(
        feature_config=feature_name
    )

    processed_inner_train = (
        inner_pipeline.fit_transform(
            inner_train
        )
    )

    processed_inner_stop = (
        inner_pipeline.transform(
            inner_stop,
            include_rul=True
        )
    )

    inner_features = (
        inner_pipeline.get_model_features()
    )

    # Fit a separate pipeline on all outer
    # training engines for final refitting.

    outer_pipeline = AdvancedPreprocessingPipeline(
        feature_config=feature_name
    )

    processed_outer_train = (
        outer_pipeline.fit_transform(
            outer_train
        )
    )

    processed_outer_eval = (
        outer_pipeline.transform(
            outer_eval,
            include_rul=True
        )
    )

    outer_features = (
        outer_pipeline.get_model_features()
    )

    evaluation_points = create_evaluation_points(
        outer_eval,
        fractions=tuple(
            cv_config["observation_fractions"]
        ),
        min_observed_cycles=(
            cv_config["min_observed_cycles"]
        )
    )

    selected_eval = select_evaluation_rows(
        processed_outer_eval,
        evaluation_points
    )

    forbidden = {
        "engine_id",
        "RUL",
        "RUL_capped",
        "observation_fraction",
        "observed_lifetime_fraction"
    }

    if forbidden.intersection(inner_features):

        raise ValueError(
            "Inner feature leakage detected"
        )

    if forbidden.intersection(outer_features):

        raise ValueError(
            "Outer feature leakage detected"
        )

    return {

        "fold_id": fold_id,

        "inner_train": processed_inner_train,

        "inner_stop": processed_inner_stop,

        "inner_features": inner_features,

        "outer_train": processed_outer_train,

        "outer_eval": selected_eval,

        "outer_features": outer_features
    }


# --------------------------------------------------
# Prediction integrity verification
# --------------------------------------------------

def verify_prediction_integrity(
    predictions,
    expected_points
):

    keys = [
        "engine_id",
        "cycle"
    ]

    expected = (
        expected_points[
            keys + ["RUL"]
        ]
        .rename(
            columns={
                "RUL": "Actual_RUL"
            }
        )
        .sort_values(keys)
        .reset_index(drop=True)
    )

    for experiment, group in predictions.groupby(
        "Experiment"
    ):

        if group.duplicated(keys).any():

            raise ValueError(
                f"Duplicate predictions: {experiment}"
            )

        actual = (
            group[
                keys + ["Actual_RUL"]
            ]
            .sort_values(keys)
            .reset_index(drop=True)
        )

        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_dtype=False
        )

        if not np.isfinite(
            group["Predicted_RUL"].to_numpy()
        ).all():

            raise ValueError(
                f"Invalid predictions: {experiment}"
            )

        if (group["Predicted_RUL"] < 0).any():

            raise ValueError(
                f"Negative RUL predictions: {experiment}"
            )

        if (
            group["Predicted_RUL"]
            > group["RUL_Cap"]
        ).any():

            raise ValueError(
                f"Prediction cap exceeded: {experiment}"
            )

    print(
        "\nPrediction integrity verification: PASSED"
    )


# --------------------------------------------------
# Near-failure evaluation
# --------------------------------------------------

def calculate_near_failure_metrics(
    predictions
):

    rows = []

    for experiment, group in predictions.groupby(
        "Experiment"
    ):

        for threshold in [25, 50]:

            selected = group[
                group["Actual_RUL"] <= threshold
            ]

            if selected.empty:

                continue

            metrics = evaluate_model(
                selected["Actual_RUL"],
                selected["Predicted_RUL"]
            )

            errors = (
                selected["Predicted_RUL"]
                - selected["Actual_RUL"]
            )

            positive_errors = errors[
                errors > 0
            ]

            rows.append({

                "Experiment": experiment,

                "Feature_Config": (
                    group["Feature_Config"].iloc[0]
                ),

                "RUL_Cap": int(
                    group["RUL_Cap"].iloc[0]
                ),

                "RUL_Threshold": threshold,

                "Unique_Engines": (
                    selected["engine_id"].nunique()
                ),

                "Max_Overprediction": float(
                    max(0, errors.max())
                ),

                "Mean_Overprediction": float(
                    positive_errors.mean()
                    if len(positive_errors)
                    else 0
                ),

                "Overprediction_Above_10_Rate": float(
                    (errors > 10).mean() * 100
                ),

                "Overprediction_Above_20_Rate": float(
                    (errors > 20).mean() * 100
                ),

                **metrics
            })

    return pd.DataFrame(rows)


# --------------------------------------------------
# Compare against previous RUL experiment
# --------------------------------------------------

def verify_reference_performance(
    comparison,
    report_dir,
    subset
):

    previous_path = (

        REPORTS_DIR

        / subset

        / "rul_target_experiment"

        / "experiment_comparison.csv"
    )

    if not previous_path.exists():

        raise FileNotFoundError(
            f"Missing reference report: {previous_path}"
        )

    previous = pd.read_csv(previous_path)

    rows = []

    for cap in RUL_CAPS:

        old = previous[
            previous["Experiment"] == f"Cap_{cap}"
        ]

        new = comparison[
            comparison["Experiment"]
            == f"F0_Cap_{cap}"
        ]

        if len(old) != 1 or len(new) != 1:

            raise ValueError(
                f"Missing reference configuration: {cap}"
            )

        old_rmse = float(
            old["RMSE"].iloc[0]
        )

        new_rmse = float(
            new["RMSE"].iloc[0]
        )

        old_mae = float(
            old["MAE"].iloc[0]
        )

        new_mae = float(
            new["MAE"].iloc[0]
        )

        rows.append({

            "RUL_Cap": cap,

            "Previous_RMSE": old_rmse,

            "Current_RMSE": new_rmse,

            "RMSE_Difference": (
                new_rmse - old_rmse
            ),

            "Previous_MAE": old_mae,

            "Current_MAE": new_mae,

            "MAE_Difference": (
                new_mae - old_mae
            ),

            "Reference_Match": bool(

                np.isclose(
                    old_rmse,
                    new_rmse,
                    rtol=1e-5,
                    atol=1e-4
                )

                and np.isclose(
                    old_mae,
                    new_mae,
                    rtol=1e-5,
                    atol=1e-4
                )
            )
        })

    result = pd.DataFrame(rows)

    result.to_csv(
        report_dir / "reference_verification.csv",
        index=False
    )

    print("\n--- Reference Verification ---")

    print(
        result.to_string(index=False)
    )

    if not result["Reference_Match"].all():

        print(
            "\nWARNING: F0 reference metrics differ. "
            "Investigate before interpreting improvements."
        )

    return result


# --------------------------------------------------
# Feature improvement comparison
# --------------------------------------------------

def calculate_feature_improvements(
    comparison
):

    result = comparison.copy()

    for cap in RUL_CAPS:

        reference = result[
            result["Experiment"]
            == f"F0_Cap_{cap}"
        ]

        if len(reference) != 1:

            raise ValueError(
                f"Missing F0 reference for cap {cap}"
            )

        reference_rmse = float(
            reference["RMSE"].iloc[0]
        )

        reference_nasa = float(
            reference["Mean_NASA_Score"].iloc[0]
        )

        mask = result["RUL_Cap"] == cap

        result.loc[
            mask,
            "Reference_RMSE"
        ] = reference_rmse

        result.loc[
            mask,
            "RMSE_Improvement_Percent"
        ] = (

            (
                reference_rmse
                - result.loc[mask, "RMSE"]
            )

            / reference_rmse

            * 100
        )

        result.loc[
            mask,
            "NASA_Improvement_Percent"
        ] = (

            (
                reference_nasa
                - result.loc[
                    mask,
                    "Mean_NASA_Score"
                ]
            )

            / reference_nasa

            * 100
        )

    return result


# --------------------------------------------------
# Visualization
# --------------------------------------------------

def save_experiment_plots(
    comparison,
    near_failure,
    range_metrics,
    predictions,
    figure_dir
):

    figure_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 1. Overall RMSE leaderboard

    ordered = comparison.sort_values(
        "RMSE",
        ascending=False
    )

    fig, ax = plt.subplots(
        figsize=(11, 11)
    )

    ax.barh(
        ordered["Experiment"],
        ordered["RMSE"]
    )

    ax.set_xlabel("RMSE (cycles)")

    ax.set_title(
        "Advanced Feature Experiment Leaderboard"
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        figure_dir / "rmse_leaderboard.png",
        dpi=200
    )

    plt.close(fig)

    # 2. Feature configuration and RUL cap heatmap

    matrix = comparison.pivot(
        index="Feature_Config",
        columns="RUL_Cap",
        values="RMSE"
    ).reindex(FEATURE_NAMES)

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    image = ax.imshow(
        matrix.to_numpy(),
        cmap="viridis_r",
        aspect="auto"
    )

    ax.set_xticks(
        range(len(matrix.columns))
    )

    ax.set_xticklabels(
        matrix.columns
    )

    ax.set_yticks(
        range(len(matrix.index))
    )

    ax.set_yticklabels(
        matrix.index
    )

    ax.set_xlabel("RUL Training Cap")

    ax.set_ylabel("Feature Configuration")

    ax.set_title(
        "RMSE Across Features and RUL Caps"
    )

    for i in range(len(matrix.index)):

        for j in range(len(matrix.columns)):

            ax.text(
                j,
                i,
                f"{matrix.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                color="white",
                bbox={
                    "facecolor": "black",
                    "alpha": 0.45,
                    "edgecolor": "none"
                }
            )

    fig.colorbar(
        image,
        ax=ax,
        label="RMSE"
    )

    fig.tight_layout()

    fig.savefig(
        figure_dir / "feature_cap_heatmap.png",
        dpi=200
    )

    plt.close(fig)

    # 3. NASA penalty comparison

    nasa = comparison.sort_values(
        "Mean_NASA_Score",
        ascending=False
    )

    fig, ax = plt.subplots(
        figsize=(11, 11)
    )

    ax.barh(
        nasa["Experiment"],
        nasa["Mean_NASA_Score"]
    )

    ax.set_xscale("log")

    ax.set_xlabel(
        "Mean NASA Penalty (log scale)"
    )

    ax.set_title(
        "NASA Penalty Comparison"
    )

    fig.tight_layout()

    fig.savefig(
        figure_dir / "nasa_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # 4. Near-failure accuracy

    critical = near_failure[
        near_failure["RUL_Threshold"] == 25
    ].sort_values(
        "RMSE",
        ascending=False
    )

    fig, ax = plt.subplots(
        figsize=(11, 11)
    )

    ax.barh(
        critical["Experiment"],
        critical["RMSE"]
    )

    ax.set_xlabel("RMSE (cycles)")

    ax.set_title(
        "Near-Failure Accuracy: Actual RUL <= 25"
    )

    fig.tight_layout()

    fig.savefig(
        figure_dir / "near_failure_rmse.png",
        dpi=200
    )

    plt.close(fig)

    # 5. Overall versus near-failure accuracy

    merged = comparison.merge(

        critical[
            ["Experiment", "RMSE"]
        ].rename(
            columns={
                "RMSE": "Near_Failure_RMSE"
            }
        ),

        on="Experiment",

        validate="one_to_one"
    )

    fig, ax = plt.subplots(
        figsize=(11, 8)
    )

    for cap, group in merged.groupby("RUL_Cap"):

        ax.scatter(

            group["RMSE"],

            group["Near_Failure_RMSE"],

            label=f"Cap {cap}",

            s=65
        )

        for _, row in group.iterrows():

            ax.annotate(

                row["Feature_Config"],

                (
                    row["RMSE"],
                    row["Near_Failure_RMSE"]
                ),

                xytext=(4, 4),

                textcoords="offset points",

                fontsize=8
            )

    ax.set_xlabel("Overall RMSE")

    ax.set_ylabel("Near-Failure RMSE")

    ax.set_title(
        "Overall Accuracy vs Near-Failure Accuracy"
    )

    ax.legend()

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        figure_dir / "accuracy_tradeoff.png",
        dpi=200
    )

    plt.close(fig)

    # 6. Performance by degradation stage

    best_names = (
        comparison.nsmallest(5, "RMSE")[
            "Experiment"
        ].tolist()
    )

    selected_names = list(
        dict.fromkeys(
            best_names + ["F0_Cap_175"]
        )
    )

    range_order = [

        "0-25",

        "26-50",

        "51-75",

        "76-100",

        "101-125",

        "126-150",

        "151+"
    ]

    fig, ax = plt.subplots(
        figsize=(12, 7)
    )

    for name in selected_names:

        group = range_metrics[
            range_metrics["Experiment"] == name
        ]

        values = (

            group.set_index("RUL_Range")["RMSE"]

            .reindex(range_order)
        )

        ax.plot(

            range_order,

            values,

            marker="o",

            label=name
        )

    ax.set_xlabel("Actual RUL Range")

    ax.set_ylabel("RMSE")

    ax.set_title(
        "Performance Across Degradation Stages"
    )

    ax.legend()

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        figure_dir / "degradation_stage_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # 7. Actual versus predicted RUL

    best_name = comparison.iloc[0]["Experiment"]

    selected = predictions[
        predictions["Experiment"] == best_name
    ]

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    ax.scatter(

        selected["Actual_RUL"],

        selected["Predicted_RUL"],

        alpha=0.6
    )

    maximum = max(

        selected["Actual_RUL"].max(),

        selected["Predicted_RUL"].max()
    )

    ax.plot(

        [0, maximum],

        [0, maximum],

        linestyle="--",

        label="Perfect prediction"
    )

    ax.set_xlabel("Actual RUL")

    ax.set_ylabel("Predicted RUL")

    ax.set_title(
        f"Actual vs Predicted RUL: {best_name}"
    )

    ax.legend()

    ax.grid(alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        figure_dir / "best_model_predictions.png",
        dpi=200
    )

    plt.close(fig)


# --------------------------------------------------
# Main experiment runner
# --------------------------------------------------

def run_feature_experiment(subset="FD001"):

    start_time = time.perf_counter()

    report_dir = (

        REPORTS_DIR

        / subset

        / "feature_experiment"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    development = load_development_data(
        subset
    )

    cv_config = load_cv_plan(
        subset
    )

    folds = cv_config["folds"]

    validate_engine_folds(
        folds,
        development["engine_id"].unique()
    )

    expected_points = pd.read_csv(

        REPORTS_DIR

        / subset

        / "cross_validation"

        / "all_evaluation_points.csv"
    )

    all_metrics = []

    all_predictions = []

    preparation_records = []

    total_runs = (

        len(FEATURE_NAMES)

        * len(RUL_CAPS)

        * len(folds)
    )

    completed_runs = 0

    print(
        "\n--- Advanced Feature Experiments ---"
    )

    print(
        f"Feature configurations: {len(FEATURE_NAMES)}"
    )

    print(
        f"RUL caps: {RUL_CAPS}"
    )

    print(
        f"Total experiment-fold runs: {total_runs}"
    )

    print(
        f"Total model fits: {total_runs * 2}"
    )

    for feature_name in FEATURE_NAMES:

        print(
            f"\n--- Configuration: {feature_name} ---"
        )

        for fold in folds:

            preparation_start = time.perf_counter()

            fold_data = prepare_feature_fold(

                development,

                fold,

                cv_config,

                feature_name
            )

            preparation_time = (

                time.perf_counter()

                - preparation_start
            )

            preparation_records.append({

                "Feature_Config": feature_name,

                "Fold": fold["fold_id"],

                "Inner_Features": len(
                    fold_data["inner_features"]
                ),

                "Outer_Features": len(
                    fold_data["outer_features"]
                ),

                "Preparation_Time_Seconds": (
                    preparation_time
                )
            })

            print(

                f"Fold {fold['fold_id']} prepared | "

                f"Features: "
                f"{len(fold_data['outer_features'])} | "

                f"Preparation: "
                f"{preparation_time:.2f}s"
            )

            for cap in RUL_CAPS:

                metrics, predictions = (
                    train_experiment_fold(
                        fold_data,
                        cap
                    )
                )

                experiment_name = (
                    f"{feature_name}_Cap_{cap}"
                )

                metrics["Experiment"] = (
                    experiment_name
                )

                metrics["Feature_Config"] = (
                    feature_name
                )

                metrics["RUL_Cap"] = cap

                predictions["Experiment"] = (
                    experiment_name
                )

                predictions["Feature_Config"] = (
                    feature_name
                )

                predictions["RUL_Cap"] = cap

                all_metrics.append(metrics)

                all_predictions.append(predictions)

                completed_runs += 1

                print(

                    f"[{completed_runs}/{total_runs}] "

                    f"{experiment_name} | "

                    f"Fold {fold['fold_id']} | "

                    f"RMSE: {metrics['RMSE']:.4f} | "

                    f"MAE: {metrics['MAE']:.4f} | "

                    f"Mean NASA: "
                    f"{metrics['Mean_NASA_Score']:.4f}"
                )

                # Save progress after every run.

                pd.DataFrame(
                    all_metrics
                ).to_csv(

                    report_dir / "partial_fold_metrics.csv",

                    index=False
                )

                pd.concat(

                    all_predictions,

                    ignore_index=True

                ).to_csv(

                    report_dir
                    / "partial_predictions.csv",

                    index=False
                )

            # Release the current fold data before
            # preparing the next configuration.

            del fold_data

    fold_metrics = pd.DataFrame(
        all_metrics
    )

    predictions = pd.concat(

        all_predictions,

        ignore_index=True
    )

    expected_experiments = (

        len(FEATURE_NAMES)

        * len(RUL_CAPS)
    )

    assert len(fold_metrics) == total_runs

    assert predictions[
        "Experiment"
    ].nunique() == expected_experiments

    assert len(predictions) == (

        expected_experiments

        * len(expected_points)
    )

    verify_prediction_integrity(
        predictions,
        expected_points
    )

    comparison = summarize_experiments(

        predictions,

        fold_metrics
    )

    experiment_metadata = (

        fold_metrics[

            [
                "Experiment",
                "Feature_Config",
                "RUL_Cap"
            ]
        ]

        .drop_duplicates()
    )

    # Avoid duplicate metadata columns if the
    # shared summarizer already returns them.

    comparison = comparison.drop(

        columns=[
            "Feature_Config",
            "RUL_Cap"
        ],

        errors="ignore"
    )

    comparison = comparison.merge(

        experiment_metadata,

        on="Experiment",

        validate="one_to_one"
    )

    comparison = calculate_feature_improvements(
        comparison
    )

    comparison = comparison.sort_values(

        "RMSE"

    ).reset_index(drop=True)

    range_metrics = summarize_rul_ranges(
        predictions
    )

    near_failure = calculate_near_failure_metrics(
        predictions
    )

    preparation_df = pd.DataFrame(
        preparation_records
    )

    # Add critical-stage metrics to the main
    # comparison report.

    critical = near_failure[
        near_failure["RUL_Threshold"] == 25
    ][

        [
            "Experiment",
            "RMSE",
            "Prediction_Bias",
            "Late_Prediction_Rate",
            "Max_Overprediction",
            "Overprediction_Above_10_Rate"
        ]

    ].rename(

        columns={

            "RMSE": "Critical_RMSE",

            "Prediction_Bias": "Critical_Bias",

            "Late_Prediction_Rate": (
                "Critical_Late_Rate"
            ),

            "Max_Overprediction": (
                "Critical_Max_Overprediction"
            ),

            "Overprediction_Above_10_Rate": (
                "Critical_Overprediction_Above_10_Rate"
            )
        }
    )

    comparison = comparison.merge(

        critical,

        on="Experiment",

        validate="one_to_one"
    )

    # Save complete experiment reports.

    fold_metrics.to_csv(

        report_dir / "fold_metrics.csv",

        index=False
    )

    predictions.to_csv(

        report_dir / "out_of_fold_predictions.csv",

        index=False
    )

    comparison.to_csv(

        report_dir / "experiment_comparison.csv",

        index=False
    )

    range_metrics.to_csv(

        report_dir / "rul_range_metrics.csv",

        index=False
    )

    near_failure.to_csv(

        report_dir / "near_failure_metrics.csv",

        index=False
    )

    preparation_df.to_csv(

        report_dir / "preparation_metrics.csv",

        index=False
    )

    reference = verify_reference_performance(

        comparison,

        report_dir,

        subset
    )

    save_experiment_plots(

        comparison,

        near_failure,

        range_metrics,

        predictions,

        report_dir / "figures"
    )

    best = comparison.iloc[0]

    best_nasa = comparison.loc[
        comparison["Mean_NASA_Score"].idxmin()
    ]

    best_critical = comparison.loc[
        comparison["Critical_RMSE"].idxmin()
    ]

    runtime = (

        time.perf_counter()

        - start_time
    )

    metadata = {

        "subset": subset,

        "random_state": RANDOM_STATE,

        "feature_configurations": {

            name: FEATURE_CONFIGS[name].to_dict()

            for name in FEATURE_NAMES
        },

        "rul_caps": list(RUL_CAPS),

        "number_of_folds": len(folds),

        "experiment_fold_runs": total_runs,

        "total_model_fits": total_runs * 2,

        "total_predictions": len(predictions),

        "evaluation_target": "Uncapped RUL",

        "selection_metric": "RMSE",

        "best_rmse_candidate": str(
            best["Experiment"]
        ),

        "best_rmse": float(
            best["RMSE"]
        ),

        "best_nasa_candidate": str(
            best_nasa["Experiment"]
        ),

        "best_critical_candidate": str(
            best_critical["Experiment"]
        ),

        "reference_verification_passed": bool(
            reference["Reference_Match"].all()
        ),

        "total_runtime_seconds": runtime
    }

    with open(

        report_dir / "experiment_metadata.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print(
        "\n--- Feature Experiment Leaderboard ---"
    )

    display_columns = [

        "Experiment",

        "RMSE",

        "MAE",

        "Mean_NASA_Score",

        "Critical_RMSE",

        "Critical_Late_Rate",

        "RMSE_Improvement_Percent"
    ]

    print(

        comparison[display_columns].to_string(

            index=False,

            float_format=lambda value: (
                f"{value:.4f}"
            )
        )
    )

    print("\n--- Best Candidates ---")

    print(
        f"Best overall RMSE: "
        f"{best['Experiment']} "
        f"({best['RMSE']:.4f})"
    )

    print(
        f"Best NASA penalty: "
        f"{best_nasa['Experiment']} "
        f"({best_nasa['Mean_NASA_Score']:.4f})"
    )

    print(
        f"Best near-failure RMSE: "
        f"{best_critical['Experiment']} "
        f"({best_critical['Critical_RMSE']:.4f})"
    )

    print(
        f"Total predictions: {len(predictions)}"
    )

    print(
        f"Total runtime: {runtime:.2f}s"
    )

    print(
        f"\nReports saved to:\n{report_dir}"
    )

    # Remove temporary progress files only after
    # successful completion of all reports.

    for filename in [

        "partial_fold_metrics.csv",

        "partial_predictions.csv"
    ]:

        path = report_dir / filename

        if path.exists():

            path.unlink()

    print(
        "\nFeature experiments completed successfully!"
    )


if __name__ == "__main__":

    run_feature_experiment("FD001")
