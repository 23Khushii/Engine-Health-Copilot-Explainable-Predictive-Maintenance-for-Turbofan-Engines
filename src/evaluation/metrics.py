
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

def validate_predictions(y_true, y_pred):
    """Validate actual and predicted RUL values."""

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError(
            "Inputs must be one-dimensional arrays"
        )

    if y_true.shape != y_pred.shape:
        raise ValueError(
            "Actual and predicted values must have "
            "the same shape"
        )

    if y_true.size == 0:
        raise ValueError("Input arrays cannot be empty")

    if not np.isfinite(y_true).all():
        raise ValueError(
            "Actual RUL contains non-finite values"
        )

    if not np.isfinite(y_pred).all():
        raise ValueError(
            "Predicted RUL contains non-finite values"
        )

    if (y_true < 0).any():
        raise ValueError(
            "Actual RUL cannot be negative"
        )

    return y_true, y_pred

def calculate_mae(y_true, y_pred):
    """Calculate Mean Absolute Error."""

    y_true, y_pred = validate_predictions(
        y_true, y_pred
    )

    return float(
        mean_absolute_error(y_true, y_pred)
    )

def calculate_rmse(y_true, y_pred):
    """Calculate Root Mean Squared Error."""

    y_true, y_pred = validate_predictions(
        y_true, y_pred
    )

    return float(
        np.sqrt(
            mean_squared_error(y_true, y_pred)
        )
    )

def calculate_nasa_score(y_true, y_pred):
    """Calculate NASA asymmetric RUL score."""

    y_true, y_pred = validate_predictions(
        y_true, y_pred
    )

    errors = y_pred - y_true

    penalties = np.empty_like(errors)

    early_mask = errors < 0
    late_mask = ~early_mask

    penalties[early_mask] = np.expm1(
        -errors[early_mask] / 13.0
    )

    penalties[late_mask] = np.expm1(
        errors[late_mask] / 10.0
    )

    return float(np.sum(penalties))

def calculate_r2(y_true, y_pred):
    """Calculate coefficient of determination."""

    y_true, y_pred = validate_predictions(
        y_true, y_pred
    )

    if len(y_true) < 2:
        return float("nan")

    if np.all(y_true == y_true[0]):
        return float("nan")

    return float(r2_score(y_true, y_pred))

def calculate_prediction_bias(y_true, y_pred):
    """Calculate mean signed prediction error."""

    y_true, y_pred = validate_predictions(
        y_true, y_pred
    )

    return float(
        np.mean(y_pred - y_true)
    )

def calculate_late_prediction_rate(y_true, y_pred):
    """Calculate percentage of RUL overestimations."""

    y_true, y_pred = validate_predictions(
        y_true, y_pred
    )

    return float(
        np.mean(y_pred > y_true) * 100
    )

def evaluate_model(y_true, y_pred):
    """Calculate all model evaluation metrics."""

    y_true, y_pred = validate_predictions(
        y_true, y_pred
    )

    nasa_score = calculate_nasa_score(
        y_true, y_pred
    )

    results = {
        "MAE": calculate_mae(y_true, y_pred),

        "RMSE": calculate_rmse(y_true, y_pred),

        "NASA_Score": nasa_score,

        "Mean_NASA_Score": (
            nasa_score / len(y_true)
        ),

        "R2": calculate_r2(y_true, y_pred),

        "Prediction_Bias": (
            calculate_prediction_bias(
                y_true, y_pred
            )
        ),

        "Late_Prediction_Rate": (
            calculate_late_prediction_rate(
                y_true, y_pred
            )
        ),

        "Number_of_Predictions": len(y_true)
    }

    return results

def generate_error_report(y_true, y_pred):
    """Generate a detailed prediction error report."""

    y_true, y_pred = validate_predictions(
        y_true, y_pred
    )

    errors = y_pred - y_true

    report = pd.DataFrame({
        "Actual_RUL": y_true,

        "Predicted_RUL": y_pred,

        "Prediction_Error": errors,

        "Absolute_Error": np.abs(errors),

        "Squared_Error": errors ** 2,

        "Prediction_Type": np.where(
            errors > 0,
            "Late",
            np.where(
                errors < 0,
                "Early",
                "Exact"
            )
        )
    })

    return report

def print_evaluation_results(
    results,
    model_name="Model"
):
    """Display evaluation metrics."""

    print(f"\n--- {model_name} Evaluation ---")

    for metric, value in results.items():

        if metric == "Number_of_Predictions":
            print(f"{metric}: {value}")

        elif metric == "Late_Prediction_Rate":
            print(f"{metric}: {value:.2f}%")

        else:
            print(f"{metric}: {value:.4f}")

if __name__ == "__main__":

    # Synthetic predictions for verification.

    actual_rul = np.array([
        100, 80, 60, 40, 20
    ])

    predicted_rul = np.array([
        95, 85, 55, 50, 15
    ])

    results = evaluate_model(
        actual_rul,
        predicted_rul
    )

    print_evaluation_results(
        results,
        model_name="Sample Model"
    )

    report = generate_error_report(
        actual_rul,
        predicted_rul
    )

    print("\nDetailed Error Report:")

    print(report.to_string(index=False))

    print("\n--- NASA Score Asymmetry Check ---")

    early_score = calculate_nasa_score(
        [30], [20]
    )

    late_score = calculate_nasa_score(
        [30], [40]
    )

    print(f"Early prediction: {early_score:.4f}")

    print(f"Late prediction: {late_score:.4f}")

    assert late_score > early_score

    assert calculate_nasa_score(
        [30], [30]
    ) == 0

    print("\nEvaluation metrics verified successfully!")