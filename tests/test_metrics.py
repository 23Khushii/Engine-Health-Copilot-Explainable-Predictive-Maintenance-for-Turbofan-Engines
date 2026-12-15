
import math

import numpy as np
import pytest

from src.evaluation.metrics import (
    validate_predictions,
    calculate_mae,
    calculate_rmse,
    calculate_nasa_score,
    calculate_r2,
    calculate_prediction_bias,
    calculate_late_prediction_rate,
    evaluate_model,
    generate_error_report,
    print_evaluation_results
)


def test_valid_predictions():

    actual, predicted = validate_predictions(
        [10, 20],
        [12, 18]
    )

    np.testing.assert_array_equal(actual, [10, 20])
    np.testing.assert_array_equal(predicted, [12, 18])


@pytest.mark.parametrize(
    "actual,predicted",
    [
        ([], []),
        ([10], [10, 20]),
        ([[10]], [[10]]),
        ([np.nan], [10]),
        ([10], [np.nan]),
        ([np.inf], [10]),
        ([10], [np.inf]),
        ([-1], [10])
    ]
)
def test_invalid_predictions(actual, predicted):

    with pytest.raises(ValueError):
        validate_predictions(actual, predicted)


def test_mae():

    assert calculate_mae(
        [10, 20, 30],
        [12, 17, 35]
    ) == pytest.approx(10 / 3)


def test_rmse():

    expected = math.sqrt((4 + 9 + 25) / 3)

    assert calculate_rmse(
        [10, 20, 30],
        [12, 17, 35]
    ) == pytest.approx(expected)


def test_perfect_predictions():

    actual = [10, 20, 30]

    results = evaluate_model(actual, actual)

    assert results["MAE"] == 0
    assert results["RMSE"] == 0
    assert results["NASA_Score"] == 0
    assert results["R2"] == 1
    assert results["Prediction_Bias"] == 0
    assert results["Late_Prediction_Rate"] == 0


def test_nasa_early_prediction():

    expected = math.exp(10 / 13) - 1

    assert calculate_nasa_score(
        [30], [20]
    ) == pytest.approx(expected)


def test_nasa_late_prediction():

    expected = math.exp(10 / 10) - 1

    assert calculate_nasa_score(
        [30], [40]
    ) == pytest.approx(expected)


def test_nasa_asymmetry():

    early = calculate_nasa_score([30], [20])
    late = calculate_nasa_score([30], [40])

    assert late > early


def test_nasa_score_aggregation():

    expected = (
        math.exp(5 / 13) - 1
        + math.exp(10 / 10) - 1
    )

    assert calculate_nasa_score(
        [20, 30, 40],
        [15, 40, 40]
    ) == pytest.approx(expected)


def test_r2():

    assert calculate_r2(
        [10, 20, 30],
        [10, 20, 30]
    ) == pytest.approx(1.0)


def test_r2_constant_target():

    assert np.isnan(
        calculate_r2([10, 10], [9, 11])
    )


def test_r2_single_observation():

    assert np.isnan(
        calculate_r2([10], [12])
    )


def test_prediction_bias():

    assert calculate_prediction_bias(
        [10, 20, 30],
        [12, 17, 35]
    ) == pytest.approx(4 / 3)


def test_late_prediction_rate():

    assert calculate_late_prediction_rate(
        [10, 20, 30, 40],
        [11, 19, 30, 45]
    ) == pytest.approx(50.0)


def test_evaluation_result_fields():

    results = evaluate_model(
        [10, 20, 30],
        [12, 17, 35]
    )

    expected_keys = {
        "MAE",
        "RMSE",
        "NASA_Score",
        "Mean_NASA_Score",
        "R2",
        "Prediction_Bias",
        "Late_Prediction_Rate",
        "Number_of_Predictions"
    }

    assert set(results) == expected_keys

    assert results["Number_of_Predictions"] == 3

    assert results["Mean_NASA_Score"] == (
        pytest.approx(results["NASA_Score"] / 3)
    )


def test_error_report():

    report = generate_error_report(
        [10, 20, 30],
        [8, 20, 35]
    )

    assert len(report) == 3

    assert report["Prediction_Type"].tolist() == [
        "Early",
        "Exact",
        "Late"
    ]

    np.testing.assert_array_equal(
        report["Prediction_Error"],
        [-2, 0, 5]
    )

    np.testing.assert_array_equal(
        report["Absolute_Error"],
        [2, 0, 5]
    )

    np.testing.assert_array_equal(
        report["Squared_Error"],
        [4, 0, 25]
    )


def test_print_evaluation_results(capsys):

    results = evaluate_model(
        [10, 20],
        [12, 18]
    )

    print_evaluation_results(
        results,
        model_name="Test Model"
    )

    output = capsys.readouterr().out

    assert "Test Model Evaluation" in output
    assert "Number_of_Predictions: 2" in output
    assert "Late_Prediction_Rate: 50.00%" in output
    assert "MAE: 2.0000" in output
