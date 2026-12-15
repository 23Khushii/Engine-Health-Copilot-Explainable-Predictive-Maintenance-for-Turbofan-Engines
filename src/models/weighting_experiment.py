
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.models.xgboost_model import DEFAULT_PARAMS

from src.models.sample_weighting import (
    WEIGHTING_CONFIGS,
)

from src.models.weighted_xgboost import (
    train_weighted_experiment_fold,
)

from src.models.optuna_optimizer import (
    load_config,
)

from src.models.optuna_objective import (
    FoldDataCache,
    verify_fold_predictions,
    aggregate_trial_metrics,
    json_safe,
)


# --------------------------------------------------
# Experiment configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "FD001"
    / "weighting_experiment"
)

REFINEMENT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "FD001"
    / "optuna_refinement"
)

CONFIG_PATH = (
    PROJECT_ROOT
    / "configs"
    / "xgboost_refinement.yaml"
)

FEATURE_CONFIG = "F5"

RUL_CAP = 175

WEIGHTING_NAMES = tuple(
    WEIGHTING_CONFIGS.keys()
)


# --------------------------------------------------
# Candidate configurations
# --------------------------------------------------

def load_candidate_configurations(config):

    candidates = {}

    baseline_params = DEFAULT_PARAMS.copy()

    baseline_params["verbosity"] = 0

    baseline_params["max_bin"] = 256

    candidates["B0"] = {
        "source": "Original F5 Cap175",
        "reference_trial": 0,
        "model_parameters": baseline_params,
    }

    for candidate_name, trial_number in [
        ("B1", 29),
        ("B2", 31),
    ]:

        metadata_path = (
            REFINEMENT_DIR
            / "trials"
            / f"trial_{trial_number:05d}"
            / "trial_metadata.json"
        )

        if not metadata_path.exists():

            raise FileNotFoundError(
                f"Missing trial metadata: {metadata_path}"
            )

        # Load effective parameters directly from
        # the persistent study instead of guessing
        # the metadata structure.
        import optuna

        from optuna.trial import TrialState

        from src.models.optuna_optimizer import (
            resolve_project_path,
        )

        database_path = resolve_project_path(
            config["study"]["storage_path"]
        )

        if not database_path.is_file():
            raise FileNotFoundError(database_path)

        study = optuna.load_study(
            study_name=config["study"]["name"],
            storage=f"sqlite:///{database_path.as_posix()}",
        )

        matches = [
            trial
            for trial in study.get_trials(
                deepcopy=False
            )
            if trial.number == trial_number
        ]

        if len(matches) != 1:

            raise RuntimeError(
                f"Cannot identify trial {trial_number}."
            )

        trial = matches[0]

        if trial.state != TrialState.COMPLETE:

            raise RuntimeError(
                f"Trial {trial_number} is not complete."
            )

        if (
            trial.params.get("feature_config")
            != FEATURE_CONFIG
        ):

            raise ValueError(
                "Unexpected feature configuration."
            )

        if trial.params.get("rul_cap") != RUL_CAP:

            raise ValueError(
                "Unexpected RUL cap."
            )

        parameters = trial.user_attrs.get(
            "effective_model_parameters"
        )

        if not isinstance(parameters, dict):

            raise ValueError(
                f"Missing effective parameters "
                f"for trial {trial_number}."
            )

        candidates[candidate_name] = {
            "source": (
                f"Refinement Trial {trial_number}"
            ),
            "reference_trial": trial_number,
            "model_parameters": parameters.copy(),
        }

    return candidates


# --------------------------------------------------
# Reference prediction verification
# --------------------------------------------------

def verify_reference_predictions(
    candidate,
    predictions,
):

    trial_number = candidate["reference_trial"]

    reference_path = (
        REFINEMENT_DIR
        / "trials"
        / f"trial_{trial_number:05d}"
        / "predictions.csv"
    )

    if not reference_path.exists():

        raise FileNotFoundError(
            reference_path
        )

    reference = pd.read_csv(
        reference_path
    )

    columns = [
        "engine_id",
        "cycle",
        "Actual_RUL",
        "Predicted_RUL",
    ]

    actual = predictions[columns].sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    expected = reference[columns].sort_values(
        ["engine_id", "cycle"]
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        actual[
            ["engine_id", "cycle", "Actual_RUL"]
        ],
        expected[
            ["engine_id", "cycle", "Actual_RUL"]
        ],
        check_dtype=False,
    )

    np.testing.assert_allclose(
        actual["Predicted_RUL"],
        expected["Predicted_RUL"],
        rtol=1e-6,
        atol=1e-6,
    )

    maximum_difference = float(
        np.max(
            np.abs(
                actual["Predicted_RUL"]
                - expected["Predicted_RUL"]
            )
        )
    )

    print(
        "Reference reproduction: PASSED"
    )

    return {
        "Reference_Trial": trial_number,
        "Status": "PASSED",
        "Number_of_Predictions": len(actual),
        "Maximum_Prediction_Difference": (
            maximum_difference
        ),
    }


# --------------------------------------------------
# Prediction integrity
# --------------------------------------------------

def verify_experiment_predictions(
    predictions,
    expected_points,
):

    if predictions.duplicated(
        ["engine_id", "cycle"]
    ).any():

        raise ValueError(
            "Duplicate evaluation observations."
        )

    verify_fold_predictions(
        predictions,
        expected_points,
    )

    predicted = predictions[
        "Predicted_RUL"
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(predicted).all():

        raise ValueError(
            "Non-finite predictions detected."
        )

    if np.any(predicted < 0):

        raise ValueError(
            "Negative predictions detected."
        )

    if np.any(predicted > RUL_CAP):

        raise ValueError(
            "Predictions exceed the RUL cap."
        )


# --------------------------------------------------
# Degradation-stage metrics
# --------------------------------------------------

def calculate_stage_metrics(predictions):

    from src.evaluation.metrics import (
        evaluate_model,
    )

    stages = [
        ("Critical", 0, 25),
        ("Near_Failure", 25, 50),
        ("Degradation", 50, 100),
        ("Early_Life", 100, np.inf),
    ]

    rows = []

    for experiment, group in predictions.groupby(
        "Experiment"
    ):

        for stage, lower, upper in stages:

            if lower == 0:

                mask = (
                    (group["Actual_RUL"] >= lower)
                    & (group["Actual_RUL"] <= upper)
                )

            else:

                mask = (
                    (group["Actual_RUL"] > lower)
                    & (group["Actual_RUL"] <= upper)
                )

            selected = group.loc[mask]

            if selected.empty:
                continue

            metrics = evaluate_model(
                selected["Actual_RUL"],
                selected["Predicted_RUL"],
            )

            errors = (
                selected["Predicted_RUL"]
                - selected["Actual_RUL"]
            )

            rows.append({
                "Experiment": experiment,
                "Candidate": (
                    selected["Candidate"].iloc[0]
                ),
                "Weighting_Config": (
                    selected["Weighting_Config"].iloc[0]
                ),
                "Degradation_Stage": stage,
                "Unique_Engines": (
                    selected["engine_id"].nunique()
                ),
                "Maximum_Overprediction": max(
                    0.0,
                    float(errors.max()),
                ),
                "Overprediction_Above_10_Rate": (
                    float((errors > 10).mean() * 100)
                ),
                "Overprediction_Above_20_Rate": (
                    float((errors > 20).mean() * 100)
                ),
                **metrics,
            })

    return pd.DataFrame(rows)


# --------------------------------------------------
# Improvement against matched baseline
# --------------------------------------------------

def calculate_baseline_improvements(comparison):

    comparison = comparison.copy()

    metric_names = [
        "RMSE",
        "MAE",
        "Mean_NASA_Score",
        "Critical_RMSE",
    ]

    for metric in metric_names:

        improvement_column = (
            f"{metric}_Improvement_Percent"
        )

        comparison[improvement_column] = np.nan

        for candidate in comparison[
            "Candidate"
        ].unique():

            candidate_mask = (
                comparison["Candidate"]
                == candidate
            )

            baseline = comparison.loc[
                candidate_mask
                & (
                    comparison["Weighting_Config"]
                    == "W0"
                )
            ]

            if len(baseline) != 1:

                raise ValueError(
                    f"Invalid W0 baseline for {candidate}."
                )

            baseline_value = float(
                baseline[metric].iloc[0]
            )

            if baseline_value > 0:

                comparison.loc[
                    candidate_mask,
                    improvement_column,
                ] = (
                    (
                        baseline_value
                        - comparison.loc[
                            candidate_mask,
                            metric,
                        ]
                    )
                    / baseline_value
                    * 100
                )

    return comparison


# --------------------------------------------------
# Pareto candidate identification
# --------------------------------------------------

def identify_pareto_candidates(comparison):

    metrics = [
        "RMSE",
        "MAE",
        "Mean_NASA_Score",
        "Critical_RMSE",
    ]

    values = comparison[
        metrics
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():

        raise ValueError(
            "Invalid Pareto comparison metrics."
        )

    pareto_mask = np.ones(
        len(comparison),
        dtype=bool,
    )

    for i in range(len(values)):

        for j in range(len(values)):

            if i == j:
                continue

            dominates = (
                np.all(values[j] <= values[i])
                and np.any(values[j] < values[i])
            )

            if dominates:

                pareto_mask[i] = False
                break

    result = comparison.copy()

    result["Pareto_Optimal"] = pareto_mask

    return result


# --------------------------------------------------
# Experiment plots
# --------------------------------------------------

def save_comparison_plots(
    comparison,
    stage_metrics,
    report_dir,
):

    figures_dir = (
        report_dir / "figures"
    )

    figures_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_metrics = [
        ("RMSE", "Overall RMSE"),
        ("MAE", "Overall MAE"),
        ("Critical_RMSE", "Critical-stage RMSE"),
        ("Mean_NASA_Score", "Mean NASA Score"),
    ]

    for metric, title in plot_metrics:

        fig, ax = plt.subplots(
            figsize=(10, 6)
        )

        for candidate, group in comparison.groupby(
            "Candidate"
        ):

            ordered = group.set_index(
                "Weighting_Config"
            ).reindex(WEIGHTING_NAMES)

            ax.plot(
                WEIGHTING_NAMES,
                ordered[metric],
                marker="o",
                linewidth=2,
                label=candidate,
            )

        ax.set_title(title)
        ax.set_xlabel("Weighting strategy")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.25)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            figures_dir
            / f"{metric.lower()}_comparison.png",
            dpi=180,
        )

        plt.close(fig)

    # Overall versus critical-stage trade-off.
    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    for candidate, group in comparison.groupby(
        "Candidate"
    ):

        ax.scatter(
            group["RMSE"],
            group["Critical_RMSE"],
            s=70,
            label=candidate,
        )

        for _, row in group.iterrows():

            ax.annotate(
                row["Experiment"],
                (
                    row["RMSE"],
                    row["Critical_RMSE"],
                ),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )

    ax.set_xlabel("Overall RMSE")
    ax.set_ylabel("Critical-stage RMSE")
    ax.set_title(
        "Overall Accuracy vs Critical-stage Accuracy"
    )
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        figures_dir / "accuracy_tradeoff.png",
        dpi=180,
    )

    plt.close(fig)

    # Stage-specific performance heatmap.
    pivot = stage_metrics.pivot(
        index="Experiment",
        columns="Degradation_Stage",
        values="RMSE",
    )

    pivot = pivot.reindex(
        columns=[
            "Critical",
            "Near_Failure",
            "Degradation",
            "Early_Life",
        ]
    )

    fig, ax = plt.subplots(
        figsize=(10, 10)
    )

    image = ax.imshow(
        pivot.to_numpy(),
        aspect="auto",
        cmap="viridis",
    )

    ax.set_xticks(
        range(len(pivot.columns))
    )

    ax.set_xticklabels(
        pivot.columns,
        rotation=25,
        ha="right",
    )

    ax.set_yticks(
        range(len(pivot.index))
    )

    ax.set_yticklabels(
        pivot.index
    )

    for i in range(len(pivot.index)):

        for j in range(len(pivot.columns)):

            value = pivot.iloc[i, j]

            if np.isfinite(value):

                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                )

    fig.colorbar(
        image,
        ax=ax,
        label="RMSE",
    )

    ax.set_title(
        "Degradation-stage RMSE"
    )

    fig.tight_layout()

    fig.savefig(
        figures_dir / "stage_rmse_heatmap.png",
        dpi=180,
    )

    plt.close(fig)


# --------------------------------------------------
# Complete weighting experiment
# --------------------------------------------------

def run_weighting_experiment():

    start_time = time.perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = load_config(
        CONFIG_PATH
    )

    candidates = load_candidate_configurations(
        config
    )

    cache = FoldDataCache(
        config
    )

    # Confirm the current dataset and preprocessing
    # match the previous refinement study.
    import optuna

    from src.models.optuna_optimizer import (
        resolve_project_path,
    )

    from src.models.optuna_objective import (
        verify_study_data,
    )

    database_path = resolve_project_path(
        config["study"]["storage_path"]
    )

    study = optuna.load_study(
        study_name=config["study"]["name"],
        storage=f"sqlite:///{database_path.as_posix()}",
    )

    verify_study_data(
        study,
        cache.fingerprint,
    )

    folds = cache.folds

    expected_points = cache.expected_points

    total_experiments = (
        len(candidates)
        * len(WEIGHTING_NAMES)
    )

    total_fold_runs = (
        total_experiments * len(folds)
    )

    print("\n--- Weighting Experiment ---")

    print(
        f"Candidates: {list(candidates)}"
    )

    print(
        f"Weighting strategies: {WEIGHTING_NAMES}"
    )

    print(
        f"Feature configuration: {FEATURE_CONFIG}"
    )

    print(f"RUL cap: {RUL_CAP}")

    print(f"Total experiments: {total_experiments}")

    print(f"Total fold runs: {total_fold_runs}")

    all_predictions = []

    all_fold_metrics = []

    all_weight_summaries = []

    all_comparisons = []

    reference_verifications = []

    completed_runs = 0

    try:

        for candidate_name, candidate in (
            candidates.items()
        ):

            for weighting_name in WEIGHTING_NAMES:

                experiment_name = (
                    f"{candidate_name}_{weighting_name}"
                )

                print(
                    f"\n--- {experiment_name} ---"
                )

                experiment_predictions = []

                experiment_fold_metrics = []

                for fold in folds:

                    fold_id = int(
                        fold["fold_id"]
                    )

                    fold_data = cache.get(
                        FEATURE_CONFIG,
                        fold,
                    )

                    results, report, weight_summary = (
                        train_weighted_experiment_fold(
                            fold_data=fold_data,
                            rul_cap=RUL_CAP,
                            weighting_config=weighting_name,
                            params=candidate[
                                "model_parameters"
                            ],
                        )
                    )

                    results["Experiment"] = (
                        experiment_name
                    )

                    results["Candidate"] = (
                        candidate_name
                    )

                    results["Feature_Config"] = (
                        FEATURE_CONFIG
                    )

                    report["Experiment"] = (
                        experiment_name
                    )

                    report["Candidate"] = (
                        candidate_name
                    )

                    report["Feature_Config"] = (
                        FEATURE_CONFIG
                    )

                    weight_summary["Experiment"] = (
                        experiment_name
                    )

                    weight_summary["Candidate"] = (
                        candidate_name
                    )

                    expected_fold = expected_points.loc[
                        expected_points["fold_id"]
                        == fold_id
                    ]

                    verify_fold_predictions(
                        report,
                        expected_fold,
                    )

                    experiment_predictions.append(
                        report
                    )

                    experiment_fold_metrics.append(
                        results
                    )

                    all_weight_summaries.append(
                        weight_summary
                    )

                    completed_runs += 1

                    print(
                        f"[{completed_runs}/{total_fold_runs}] "
                        f"Fold {fold_id} | "
                        f"RMSE={results['RMSE']:.4f} | "
                        f"Trees={results['Number_of_Trees']} | "
                        f"Time={results['Training_Time_Seconds']:.2f}s"
                    )

                predictions = pd.concat(
                    experiment_predictions,
                    ignore_index=True,
                )

                fold_metrics = pd.DataFrame(
                    experiment_fold_metrics
                )

                verify_experiment_predictions(
                    predictions,
                    expected_points,
                )

                if weighting_name == "W0":

                    verification = (
                        verify_reference_predictions(
                            candidate,
                            predictions,
                        )
                    )

                    verification["Candidate"] = (
                        candidate_name
                    )

                    reference_verifications.append(
                        verification
                    )

                metrics = aggregate_trial_metrics(
                    predictions,
                    fold_metrics,
                    25,
                )

                comparison_row = {
                    "Experiment": experiment_name,
                    "Candidate": candidate_name,
                    "Weighting_Config": weighting_name,
                    "Feature_Config": FEATURE_CONFIG,
                    "RUL_Cap": RUL_CAP,
                    "Mean_Outer_ESS_Ratio": float(
                        fold_metrics[
                            "Outer_ESS_Ratio"
                        ].mean()
                    ),
                    **metrics,
                }

                all_predictions.append(
                    predictions
                )

                all_fold_metrics.append(
                    fold_metrics
                )

                all_comparisons.append(
                    comparison_row
                )

                print(
                    f"Pooled RMSE: "
                    f"{metrics['RMSE']:.6f}"
                )

                print(
                    f"Critical RMSE: "
                    f"{metrics['Critical_RMSE']:.6f}"
                )

                print(
                    f"Mean NASA Score: "
                    f"{metrics['Mean_NASA_Score']:.6f}"
                )

                # Save progress after each complete
                # five-fold experiment.
                pd.concat(
                    all_predictions,
                    ignore_index=True,
                ).to_csv(
                    REPORT_DIR
                    / "partial_predictions.csv",
                    index=False,
                )

                pd.concat(
                    all_fold_metrics,
                    ignore_index=True,
                ).to_csv(
                    REPORT_DIR
                    / "partial_fold_metrics.csv",
                    index=False,
                )

                pd.DataFrame(
                    all_comparisons
                ).to_csv(
                    REPORT_DIR
                    / "partial_comparison.csv",
                    index=False,
                )

        predictions = pd.concat(
            all_predictions,
            ignore_index=True,
        )

        fold_metrics = pd.concat(
            all_fold_metrics,
            ignore_index=True,
        )

        weight_summaries = pd.concat(
            all_weight_summaries,
            ignore_index=True,
        )

        comparison = pd.DataFrame(
            all_comparisons
        )

        expected_prediction_count = (
            total_experiments
            * len(expected_points)
        )

        if len(predictions) != expected_prediction_count:

            raise RuntimeError(
                "Unexpected total prediction count."
            )

        if len(fold_metrics) != total_fold_runs:

            raise RuntimeError(
                "Unexpected fold metric count."
            )

        if len(reference_verifications) != len(candidates):

            raise RuntimeError(
                "Incomplete reference verification."
            )

        comparison = (
            calculate_baseline_improvements(
                comparison
            )
        )

        comparison = identify_pareto_candidates(
            comparison
        )

        comparison = comparison.sort_values(
            "RMSE"
        ).reset_index(drop=True)

        stage_metrics = calculate_stage_metrics(
            predictions
        )

        predictions.to_csv(
            REPORT_DIR
            / "out_of_fold_predictions.csv",
            index=False,
        )

        fold_metrics.to_csv(
            REPORT_DIR / "fold_metrics.csv",
            index=False,
        )

        comparison.to_csv(
            REPORT_DIR
            / "experiment_comparison.csv",
            index=False,
        )

        stage_metrics.to_csv(
            REPORT_DIR / "stage_metrics.csv",
            index=False,
        )

        weight_summaries.to_csv(
            REPORT_DIR / "weight_distributions.csv",
            index=False,
        )

        pd.DataFrame(
            reference_verifications
        ).to_csv(
            REPORT_DIR / "reference_verification.csv",
            index=False,
        )

        comparison.loc[
            comparison["Pareto_Optimal"]
        ].to_csv(
            REPORT_DIR / "pareto_candidates.csv",
            index=False,
        )

        save_comparison_plots(
            comparison,
            stage_metrics,
            REPORT_DIR,
        )

        runtime = (
            time.perf_counter() - start_time
        )

        metadata = {
            "dataset": "FD001",
            "feature_config": FEATURE_CONFIG,
            "rul_cap": RUL_CAP,
            "candidates": candidates,
            "weighting_configurations": {
                name: weighting.to_dict()
                for name, weighting
                in WEIGHTING_CONFIGS.items()
            },
            "data_fingerprint": (
                cache.fingerprint
            ),
            "number_of_folds": len(folds),
            "number_of_experiments": (
                total_experiments
            ),
            "number_of_fold_runs": (
                completed_runs
            ),
            "number_of_predictions": (
                len(predictions)
            ),
            "early_stopping_weighted": False,
            "evaluation_weighted": False,
            "runtime_seconds": runtime,
            "status": "COMPLETE",
        }

        with open(
            REPORT_DIR / "experiment_metadata.json",
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                json_safe(metadata),
                file,
                indent=4,
                allow_nan=False,
            )

        print("\n--- Final Comparison ---")

        display_columns = [
            "Experiment",
            "RMSE",
            "MAE",
            "Mean_NASA_Score",
            "Critical_RMSE",
            "Critical_Late_Rate",
            "Mean_Outer_ESS_Ratio",
            "Pareto_Optimal",
        ]

        print(
            comparison[display_columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )

        print("\n--- Pareto Candidates ---")

        print(
            comparison.loc[
                comparison["Pareto_Optimal"],
                display_columns,
            ].to_string(
                index=False
            )
        )

        print(
            f"\nTotal predictions: {len(predictions)}"
        )

        print(
            f"Total runtime: {runtime:.2f}s"
        )

        print(
            f"Reports saved to: {REPORT_DIR}"
        )

        print(
            "\nWeighting experiment completed successfully."
        )

        return comparison

    finally:

        cache.clear()


if __name__ == "__main__":

    run_weighting_experiment()
