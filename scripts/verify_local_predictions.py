
"""Verify local CPU predictions against saved Colab predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.preprocessing.data_loader import load_dataset
from src.preprocessing.sequence_artifacts import load_pipeline
from src.models.lstm_model import LSTMRegressor
from src.models.lstm_training import predict
from src.models.xgboost_inference import XGBoostInferenceEngine
from src.evaluation.metrics import evaluate_model


def main():

    root = Path("models/FD001")
    report_dir = Path("reports/FD001/official_test")

    reference = pd.read_csv(
        report_dir / "predictions.csv"
    )

    history = load_dataset("FD001", "test")

    points = (
        history.sort_values(["engine_id", "cycle"])
        .groupby("engine_id")
        .tail(1)[["engine_id", "cycle"]]
        .reset_index(drop=True)
    )

    assert len(points) == 100

    # 1. XGBoost inference
    print("\n--- XGBoost Verification ---")

    xgb_engine = XGBoostInferenceEngine(
        model_dir=root / "final_xgboost"
    )

    xgb = xgb_engine.predict_latest(history)

    xgb = xgb[
        ["engine_id", "cycle", "Predicted_RUL"]
    ].rename(
        columns={"Predicted_RUL": "Local_XGBoost"}
    )

    # 2. LSTM inference
    print("\n--- LSTM Verification ---")

    lstm_dir = root / "final_lstm"

    metadata = json.loads(
        (lstm_dir / "model_metadata.json").read_text()
    )

    pipeline = load_pipeline(
        lstm_dir / "preprocessing.joblib"
    )

    checkpoint = torch.load(
        lstm_dir / "lstm_model.pt",
        map_location="cpu",
        weights_only=True
    )

    model = LSTMRegressor(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
        dropout=checkpoint["dropout"]
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.eval()

    batch = pipeline.transform(
        history,
        points=points,
        complete_lifetimes=False
    )

    assert batch.inputs.shape == (100, 75, 15)
    assert batch.targets is None

    predictions = (
        predict(model, batch, "cpu")
        * checkpoint["target_scale"]
    )

    predictions = np.clip(
        predictions,
        0,
        metadata["rul_cap"]
    )

    lstm = batch.keys.copy()
    lstm["Local_LSTM"] = predictions

    # 3. Align predictions
    keys = ["engine_id", "cycle"]

    local = xgb.merge(
        lstm,
        on=keys,
        validate="one_to_one"
    )

    assert len(local) == 100

    selection = json.loads(
        Path(
            "reports/FD001/ensemble/final_selection.json"
        ).read_text()
    )

    weights = selection["ensemble"]

    local["Local_Ensemble"] = (
        weights["xgboost_weight"] * local.Local_XGBoost
        + weights["lstm_weight"] * local.Local_LSTM
    )

    comparison = reference.merge(
        local,
        on=keys,
        validate="one_to_one"
    )

    assert len(comparison) == 100

    # 4. Reproducibility checks
    print("\n--- Prediction Reproducibility ---")

    pairs = {
        "XGBoost": ("XGBoost_RUL", "Local_XGBoost"),
        "LSTM": ("LSTM_RUL", "Local_LSTM"),
        "Hybrid": ("Ensemble_RUL", "Local_Ensemble")
    }

    results = []
    metrics = []

    for name, (original, reproduced) in pairs.items():

        expected = comparison[original].to_numpy()
        actual = comparison[reproduced].to_numpy()

        assert np.isfinite(actual).all()

        differences = np.abs(expected - actual)

        passed = bool(
            np.allclose(
                expected,
                actual,
                atol=0.001,
                rtol=0
            )
        )

        results.append({
            "Model": name,
            "Mean_Absolute_Difference": differences.mean(),
            "Max_Absolute_Difference": differences.max(),
            "Passed": passed
        })

        metrics.append({
            "Model": name,
            **evaluate_model(
                comparison.Actual_RUL,
                actual
            )
        })

    results = pd.DataFrame(results)
    metrics = pd.DataFrame(metrics)

    print(results.to_string(index=False))

    print("\n--- Local Official Test Metrics ---")
    print(metrics.to_string(index=False))

    # 5. Save verification reports
    output = report_dir / "local_verification"
    output.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        output / "prediction_comparison.csv",
        index=False
    )

    results.to_csv(
        output / "reproducibility_metrics.csv",
        index=False
    )

    metrics.to_csv(
        output / "local_model_metrics.csv",
        index=False
    )

    if not results.Passed.all():
        raise RuntimeError(
            "Prediction reproducibility check failed."
        )

    print("\nALL LOCAL PREDICTIONS VERIFIED")
    print("100 ENGINES VERIFIED")
    print("CPU INFERENCE SUCCESSFUL")


if __name__ == "__main__":
    main()
