"""
Run this script in your Colab runtime after model training.

It exports:
1) trained LSTM model
2) scaler used for AUTH_FEATURES
3) categorical maps for proto/state
4) metadata (threshold + feature order)
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd


AUTH_FEATURES = [
    "dur",
    "proto",
    "state",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sload",
    "dload",
    "sloss",
    "dloss",
    "sinpkt",
    "dinpkt",
    "sjit",
    "djit",
    "tcprtt",
    "synack",
    "ackdat",
]

# Set these to your Colab file paths
TRAIN_PATH = "/content/unsw-nb15-training-set.csv"
TEST_PATH = "/content/unsw-nb15-testing-set.csv"

# These must exist in notebook memory after training:
# - model (trained keras model)
# - scaler (fitted StandardScaler)


def export_artifacts(model, scaler, output_dir: str = "artifacts", threshold: float = 0.3):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Save model in native Keras format
    model.save(out / "anomaly_lstm.keras")
    joblib.dump(scaler, out / "scaler_auth_features.pkl")

    # Build category maps from combined train+test values
    train_df = pd.read_csv(TRAIN_PATH, usecols=["proto", "state"])
    test_df = pd.read_csv(TEST_PATH, usecols=["proto", "state"])
    merged = pd.concat([train_df, test_df], ignore_index=True).drop_duplicates(keep="first")

    category_maps = {}
    for col in ("proto", "state"):
        classes = sorted(merged[col].dropna().astype(str).unique().tolist())
        category_maps[col] = {label: idx for idx, label in enumerate(classes)}

    with (out / "category_maps.json").open("w", encoding="utf-8") as f:
        json.dump(category_maps, f, indent=2)

    metadata = {
        "threshold": threshold,
        "auth_features": AUTH_FEATURES,
    }
    with (out / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Artifacts exported to: {out.resolve()}")


# Example use in Colab cell:
# export_artifacts(model=model, scaler=scaler, output_dir="/content/artifacts", threshold=0.3)
