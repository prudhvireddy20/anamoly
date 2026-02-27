from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model

from log_orchestrator import (
    AUTH_FEATURES as ORCHESTRATOR_AUTH_FEATURES,
    decode_logs_with_orchestrator,
    load_decoder_spec_from_json,
)


AUTH_FEATURES: List[str] = [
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

ARTIFACTS_DIR = Path("artifacts")
DATASET_DIR = Path("dataset")

if AUTH_FEATURES != ORCHESTRATOR_AUTH_FEATURES:
    raise RuntimeError("AUTH_FEATURES mismatch between app and orchestrator modules.")


def _find_model_path() -> Path:
    candidate_paths = []
    for name in ("anomaly_lstm.keras", "anomaly_lstm.h5"):
        candidate_paths.append(ARTIFACTS_DIR / name)
        candidate_paths.append(Path(name))

    for path in candidate_paths:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Model file not found. Put anomaly_lstm.keras or anomaly_lstm.h5 in artifacts/ "
        "or project root."
    )


def find_model_path_optional() -> Optional[Path]:
    try:
        return _find_model_path()
    except FileNotFoundError:
        return None


@st.cache_resource(show_spinner=False)
def load_lstm_model():
    return load_model(_find_model_path())


@st.cache_data(show_spinner=False)
def load_metadata() -> Dict:
    metadata_path = ARTIFACTS_DIR / "metadata.json"
    if not metadata_path.exists():
        return {"threshold": 0.3, "auth_features": AUTH_FEATURES}
    with metadata_path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_category_maps() -> Dict[str, Dict[str, int]]:
    maps_path = ARTIFACTS_DIR / "category_maps.json"
    if maps_path.exists():
        with maps_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)
        return {col: {str(k): int(v) for k, v in mapping.items()} for col, mapping in raw.items()}

    train_file = DATASET_DIR / "unsw-nb15-training-set (1).csv"
    test_file = DATASET_DIR / "unsw-nb15-testing-set (1).csv"
    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            "category_maps.json not found and fallback dataset files are missing. "
            "Export category_maps.json from Colab."
        )

    train_df = pd.read_csv(train_file, usecols=["proto", "state"])
    test_df = pd.read_csv(test_file, usecols=["proto", "state"])
    merged = pd.concat([train_df, test_df], ignore_index=True)

    maps: Dict[str, Dict[str, int]] = {}
    for col in ("proto", "state"):
        classes = sorted(merged[col].dropna().astype(str).unique().tolist())
        maps[col] = {label: idx for idx, label in enumerate(classes)}
    return maps


@st.cache_resource(show_spinner=False)
def load_scaler() -> Tuple[StandardScaler, bool]:
    scaler_path = ARTIFACTS_DIR / "scaler_auth_features.pkl"
    if scaler_path.exists():
        return joblib.load(scaler_path), True

    train_file = DATASET_DIR / "unsw-nb15-training-set (1).csv"
    test_file = DATASET_DIR / "unsw-nb15-testing-set (1).csv"
    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            "scaler_auth_features.pkl not found and fallback dataset files are missing. "
            "Export scaler_auth_features.pkl from Colab."
        )

    ref_df = pd.concat([pd.read_csv(train_file), pd.read_csv(test_file)], ignore_index=True)
    ref_df = ref_df.drop_duplicates(keep="first")
    maps = load_category_maps()

    for col in ("proto", "state"):
        ref_df[col] = ref_df[col].astype(str).map(maps[col]).fillna(-1).astype(float)

    for feature in AUTH_FEATURES:
        ref_df[feature] = pd.to_numeric(ref_df[feature], errors="coerce")
        median_value = ref_df[feature].median()
        ref_df[feature] = ref_df[feature].fillna(median_value)

    scaler = StandardScaler()
    scaler.fit(ref_df[AUTH_FEATURES])
    return scaler, False


def preprocess_logs(df: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame, Dict[str, int]]:
    category_maps = load_category_maps()
    scaler, _ = load_scaler()

    missing_cols = [c for c in AUTH_FEATURES if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    work = df.copy()
    unknown_counts: Dict[str, int] = {}

    for col in ("proto", "state"):
        raw_values = work[col].astype(str)
        mapped = raw_values.map(category_maps[col])
        unknown_counts[col] = int(mapped.isna().sum())
        work[col] = mapped.fillna(-1)

    for feature in AUTH_FEATURES:
        work[feature] = pd.to_numeric(work[feature], errors="coerce")
        work[feature] = work[feature].fillna(work[feature].median())

    x = scaler.transform(work[AUTH_FEATURES])
    x = x.reshape((x.shape[0], len(AUTH_FEATURES), 1))
    return x, work, unknown_counts


def run_inference(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    model = load_lstm_model()
    x, work, unknown_counts = preprocess_logs(df)

    scores = model.predict(x, verbose=0).reshape(-1)
    preds = (scores > threshold).astype(int)
    labels = np.where(preds == 1, "Anomaly", "Normal")

    result = work.copy()
    result["anomaly_score"] = scores
    result["prediction"] = labels
    result["prediction_binary"] = preds

    for col, count in unknown_counts.items():
        result[f"unknown_{col}_mapped_to_-1"] = count
    return result


def run_demo_inference(df: pd.DataFrame, anomaly_percentile: float) -> pd.DataFrame:
    work = df.copy()
    numeric = work.select_dtypes(include=[np.number]).copy()

    if numeric.shape[1] == 0:
        # Try coercing all columns to numeric if input is string-heavy CSV.
        numeric = work.apply(pd.to_numeric, errors="coerce")

    if numeric.shape[1] == 0:
        raise ValueError("No numeric columns found for demo analysis.")

    numeric = numeric.replace([np.inf, -np.inf], np.nan)
    medians = numeric.median(numeric_only=True)
    numeric = numeric.fillna(medians).fillna(0.0)

    q1 = numeric.quantile(0.25)
    q3 = numeric.quantile(0.75)
    iqr = (q3 - q1).replace(0, np.nan)
    robust_z = ((numeric - medians) / iqr).abs().replace([np.inf, -np.inf], np.nan).fillna(0.0)

    raw_score = robust_z.mean(axis=1)
    anomaly_score = raw_score.rank(pct=True)
    preds = (anomaly_score >= anomaly_percentile).astype(int)
    labels = np.where(preds == 1, "Anomaly", "Normal")

    result = work.copy()
    result["anomaly_score"] = anomaly_score
    result["prediction"] = labels
    result["prediction_binary"] = preds
    result["analysis_mode"] = "demo_statistical"
    return result


def render_summary(results: pd.DataFrame):
    total = len(results)
    anomalies = int((results["prediction_binary"] == 1).sum())
    normal = total - anomalies

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Logs", total)
    c2.metric("Anomalies", anomalies)
    c3.metric("Normal", normal)

    summary = (
        results["prediction"]
        .value_counts(dropna=False)
        .rename_axis("class")
        .reset_index(name="count")
    )
    st.bar_chart(summary.set_index("class"))


def render_decoder_meta(meta: Dict):
    st.subheader("Orchestrator Parse Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Parsed Records", int(meta.get("rows_parsed", 0)))
    c2.metric("Detected Records", int(meta.get("records_detected", 0)))
    c3.metric("Parse Errors", int(meta.get("parse_errors", 0)))

    st.caption(f"Decoder: {meta.get('decoder', '-')}, parser: {meta.get('parser_type', '-')}")
    source_cov = meta.get("feature_coverage_ratio_source", {})
    final_cov = meta.get("feature_coverage_ratio_final", {})
    if source_cov and final_cov:
        cov_df = pd.DataFrame(
            {
                "feature": list(final_cov.keys()),
                "source_coverage_pct": [round(float(source_cov.get(k, 0.0)) * 100, 1) for k in final_cov.keys()],
                "final_coverage_pct": [round(float(final_cov[k]) * 100, 1) for k in final_cov.keys()],
            }
        )
        st.dataframe(cov_df, use_container_width=True)

    low_cov = meta.get("features_below_25pct_coverage", [])
    if low_cov:
        st.warning(
            "Low feature coverage (<25%) for: " + ", ".join(low_cov) + ". "
            "Use a custom decoder/value maps for better trained-value matching."
        )
    else:
        st.success("Feature extraction coverage looks healthy.")


def main():
    st.set_page_config(page_title="UNSW-NB15 LSTM Dashboard", layout="wide")
    st.title("Network Log Anomaly Dashboard")
    st.caption("Upload logs, run LSTM inference, and review anomaly predictions.")

    metadata = load_metadata()
    model_path = find_model_path_optional()
    model_mode = model_path is not None
    scaler_from_artifact = False
    scaler_error = None

    if model_mode:
        try:
            _, scaler_from_artifact = load_scaler()
        except Exception as exc:
            scaler_error = str(exc)
            model_mode = False

    with st.sidebar:
        st.subheader("Model Setup")
        if model_mode and model_path is not None:
            st.success("Mode: Trained LSTM")
            st.write(f"Model: `{model_path.name}`")
            if scaler_from_artifact:
                st.success("Scaler loaded from artifacts/scaler_auth_features.pkl")
            else:
                st.warning("Using fallback scaler fit from local dataset files.")
        else:
            st.warning("Mode: Demo (No model artifacts)")
            st.caption("Upload logs and get statistical anomaly scoring until model files are added.")
            if scaler_error:
                st.caption(f"Reason switched to demo mode: {scaler_error}")

        if model_mode:
            threshold = st.slider(
                "Decision threshold",
                min_value=0.05,
                max_value=0.95,
                value=float(metadata.get("threshold", 0.3)),
                step=0.01,
            )
            demo_percentile = None
        else:
            threshold = None
            demo_percentile = st.slider(
                "Demo anomaly percentile",
                min_value=0.70,
                max_value=0.99,
                value=0.95,
                step=0.01,
                help="Top X% highest-score rows are marked as anomalies in demo mode.",
            )

    st.subheader("Log Integration")
    source_mode = st.radio(
        "Input source",
        options=[
            "Structured CSV (already mapped to model features)",
            "Raw Firewall/Application Logs (orchestrator + decoders)",
        ],
    )

    input_df: Optional[pd.DataFrame] = None

    if source_mode == "Structured CSV (already mapped to model features)":
        uploaded = st.file_uploader("Upload logs CSV", type=["csv"], key="structured_csv")
        if not uploaded:
            st.info("Upload a CSV containing the required feature columns to start analysis.")
            st.code(", ".join(AUTH_FEATURES), language="text")
            return
        try:
            input_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read uploaded CSV: {exc}")
            return
    else:
        decoder_name = st.selectbox(
            "Decoder",
            options=[
                "auto",
                "firewall_common",
                "application_common",
                "key_value",
                "json_lines",
                "csv",
                "custom",
            ],
            help=(
                "auto: parser auto-detection + semantic normalization\n"
                "firewall_common: firewall semantics mapped to trained features\n"
                "application_common: application semantics mapped to trained features\n"
                "key_value: lines like proto=tcp state=CON sbytes=120 ...\n"
                "json_lines: one JSON object per line\n"
                "csv: raw CSV with arbitrary column names\n"
                "custom: upload decoder JSON with field_map/value_maps"
            ),
        )

        custom_decoder_spec = None
        if decoder_name == "custom":
            decoder_file = st.file_uploader(
                "Upload custom decoder JSON",
                type=["json"],
                key="custom_decoder_json",
            )
            if not decoder_file:
                st.info("Upload a custom decoder JSON file to continue.")
                return
            try:
                custom_decoder_spec = load_decoder_spec_from_json(
                    decoder_file.getvalue().decode("utf-8", errors="replace")
                )
            except Exception as exc:
                st.error(f"Invalid decoder spec: {exc}")
                return
            st.caption("Decoder JSON loaded successfully.")

        raw_logs_file = st.file_uploader(
            "Upload firewall/app raw logs",
            type=["txt", "log", "json", "csv"],
            key="raw_logs_file",
        )
        if not raw_logs_file:
            st.info("Upload raw logs to parse with the orchestrator.")
            return

        try:
            input_df, parse_meta = decode_logs_with_orchestrator(
                raw_logs_file.getvalue(),
                decoder_name=decoder_name,
                custom_decoder_spec=custom_decoder_spec,
            )
            render_decoder_meta(parse_meta)
        except Exception as exc:
            st.error(f"Log parsing failed: {exc}")
            return

    if input_df is None or len(input_df) == 0:
        st.error("No records available after parsing.")
        return

    st.write(f"Rows ready for analysis: `{len(input_df)}`")
    st.dataframe(input_df.head(10), use_container_width=True)

    if st.button("Analyze Logs", type="primary"):
        try:
            if model_mode and threshold is not None:
                results = run_inference(input_df, threshold=threshold)
            else:
                results = run_demo_inference(input_df, anomaly_percentile=float(demo_percentile))
        except Exception as exc:
            st.error(f"Inference failed: {exc}")
            return

        if model_mode:
            st.success("Analysis complete using trained LSTM.")
        else:
            st.success("Analysis complete using demo statistical mode.")
            st.info(
                "Demo mode is for visualization/testing only. Add model artifacts for real LSTM predictions."
            )
        render_summary(results)

        st.subheader("Top High-Risk Logs")
        high_risk = results.sort_values("anomaly_score", ascending=False).head(100)
        st.dataframe(high_risk, use_container_width=True)

        csv_bytes = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Full Results CSV",
            data=csv_bytes,
            file_name="anomaly_results.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
