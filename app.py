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
from soc_analytics import (
    SEVERITY_ORDER,
    add_security_enrichment,
    apply_filters,
    build_report_payload,
    compute_drift,
    compute_kpis,
    compute_roc_pr,
    threat_intel_findings,
)
from soc_charts import (
    anomaly_timeline,
    attack_pattern_sankey,
    drift_bar,
    feature_correlation_heatmap,
    roc_pr_curves,
    severity_heatmap,
    threat_intel_bar,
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


def apply_soc_theme():
    st.markdown(
        """
        <style>
        .stApp {
            background: #070b12;
            color: #d7dde8;
        }
        [data-testid="stSidebar"] {
            background: #0b111c;
            border-right: 1px solid #1f2a3a;
        }
        [data-testid="stMetric"] {
            background: #0d1420;
            border: 1px solid #203047;
            border-radius: 8px;
            padding: 14px 16px;
        }
        div[data-testid="stMetricValue"] {
            color: #f8fafc;
        }
        .soc-header {
            border-bottom: 1px solid #1f2a3a;
            padding-bottom: 12px;
            margin-bottom: 14px;
        }
        .soc-subtle {
            color: #8ea0b8;
            font-size: 0.92rem;
        }
        .alert-row {
            border: 1px solid #26354d;
            border-radius: 8px;
            padding: 10px 12px;
            margin-bottom: 8px;
            background: #0d1420;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state():
    st.session_state.setdefault("analysis_results", None)
    st.session_state.setdefault("drift_baseline", None)
    st.session_state.setdefault("analyst_notes", {})
    st.session_state.setdefault("investigation_status", {})


def render_kpis(df: pd.DataFrame):
    kpis = compute_kpis(df)
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Events", f"{kpis['total']:,}")
    c2.metric("Anomalies", f"{kpis['anomalies']:,}")
    c3.metric("Anomaly Rate", f"{kpis['anomaly_rate']:.1f}%")
    c4.metric("Critical", f"{kpis['critical']:,}")
    c5.metric("High", f"{kpis['high']:,}")
    c6.metric("Mean Score", f"{kpis['avg_score']:.2f}")


def render_live_alert_feed(df: pd.DataFrame):
    st.subheader("Real-Time Alert Feed")
    feed = df[df["severity"].isin(["Critical", "High", "Medium"])].sort_values(
        ["severity_score", "event_time"], ascending=[False, False]
    )
    if feed.empty:
        st.info("No active anomaly alerts in the current view.")
        return
    for _, row in feed.head(10).iterrows():
        st.markdown(
            f"""
            <div class="alert-row">
                <strong>{row['alert_id']}</strong> · {row['severity']} · score {row['severity_score']}
                <div class="soc-subtle">{row.get('recommended_action', 'Review')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_filters(df: pd.DataFrame) -> pd.DataFrame:
    with st.sidebar:
        st.subheader("SOC Filters")
        severities = st.multiselect(
            "Severity",
            options=SEVERITY_ORDER,
            default=[s for s in SEVERITY_ORDER if s != "Normal"],
        )
        predictions = st.multiselect(
            "Prediction",
            options=sorted(df["prediction"].astype(str).unique().tolist()) if "prediction" in df else [],
            default=sorted(df["prediction"].astype(str).unique().tolist()) if "prediction" in df else [],
        )
        proto_options = sorted(df["proto"].astype(str).dropna().unique().tolist()) if "proto" in df else []
        state_options = sorted(df["state"].astype(str).dropna().unique().tolist()) if "state" in df else []
        protos = st.multiselect("Protocol", proto_options)
        states = st.multiselect("State", state_options)
        score_range = st.slider("Anomaly Score", 0.0, 1.0, (0.0, 1.0), 0.01)
    return apply_filters(df, severities, predictions, protos, states, score_range)


def apply_investigation_state(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    statuses = st.session_state.get("investigation_status", {})
    if statuses:
        out["triage_status"] = out["alert_id"].map(statuses).fillna(out["triage_status"])
    return out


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
    st.set_page_config(page_title="SOC Anomaly Analytics", layout="wide", initial_sidebar_state="expanded")
    apply_soc_theme()
    init_state()

    st.markdown(
        """
        <div class="soc-header">
            <h1>SOC Anomaly Analytics Platform</h1>
            <div class="soc-subtle">LSTM-driven network anomaly detection, decoder orchestration, drift monitoring, and analyst triage.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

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
        st.subheader("Operations")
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

        live_refresh = st.toggle("Live dashboard refresh", value=False)
        refresh_seconds = st.slider("Refresh interval", 10, 120, 30, 5)
        if live_refresh:
            st.markdown(
                f'<meta http-equiv="refresh" content="{refresh_seconds}">',
                unsafe_allow_html=True,
            )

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

    ingest, overview, detection, drift, intel, investigation = st.tabs(
        ["Ingest", "Overview", "Detection", "Drift", "Threat Intel", "Investigation"]
    )

    input_df: Optional[pd.DataFrame] = None

    with ingest:
        st.subheader("Log Integration")
        source_mode = st.radio(
            "Input source",
            options=[
                "Structured CSV (already mapped to model features)",
                "Raw Firewall/Application Logs (orchestrator + decoders)",
            ],
            horizontal=True,
        )

        if source_mode == "Structured CSV (already mapped to model features)":
            uploaded = st.file_uploader("Upload logs CSV", type=["csv"], key="structured_csv")
            if uploaded:
                try:
                    input_df = pd.read_csv(uploaded)
                except Exception as exc:
                    st.error(f"Could not read uploaded CSV: {exc}")
                    input_df = None
            else:
                st.info("Upload a CSV containing the trained feature columns to start analysis.")
                st.code(", ".join(AUTH_FEATURES), language="text")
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
                help="Use custom when your log field names need explicit semantic mapping.",
            )

            custom_decoder_spec = None
            if decoder_name == "custom":
                decoder_file = st.file_uploader(
                    "Upload custom decoder JSON",
                    type=["json"],
                    key="custom_decoder_json",
                )
                if decoder_file:
                    try:
                        custom_decoder_spec = load_decoder_spec_from_json(
                            decoder_file.getvalue().decode("utf-8", errors="replace")
                        )
                        st.caption("Decoder JSON loaded successfully.")
                    except Exception as exc:
                        st.error(f"Invalid decoder spec: {exc}")
                        custom_decoder_spec = None
                else:
                    st.info("Upload a custom decoder JSON file to continue.")

            raw_logs_file = st.file_uploader(
                "Upload firewall/app raw logs",
                type=["txt", "log", "json", "csv"],
                key="raw_logs_file",
            )
            if raw_logs_file and (decoder_name != "custom" or custom_decoder_spec is not None):
                try:
                    input_df, parse_meta = decode_logs_with_orchestrator(
                        raw_logs_file.getvalue(),
                        decoder_name=decoder_name,
                        custom_decoder_spec=custom_decoder_spec,
                    )
                    render_decoder_meta(parse_meta)
                except Exception as exc:
                    st.error(f"Log parsing failed: {exc}")
                    input_df = None
            elif not raw_logs_file:
                st.info("Upload raw logs to parse with the orchestrator.")

        if input_df is not None and len(input_df) > 0:
            st.write(f"Rows ready for analysis: `{len(input_df)}`")
            st.dataframe(input_df.head(20), use_container_width=True)

            if st.button("Analyze Logs", type="primary"):
                try:
                    if model_mode and threshold is not None:
                        results = run_inference(input_df, threshold=threshold)
                    else:
                        results = run_demo_inference(
                            input_df, anomaly_percentile=float(demo_percentile)
                        )
                    enriched = add_security_enrichment(results)
                    if st.session_state.analysis_results is not None:
                        st.session_state.drift_baseline = st.session_state.analysis_results
                    st.session_state.analysis_results = enriched
                    st.success("Analysis complete. SOC views are updated.")
                except Exception as exc:
                    st.error(f"Inference failed: {exc}")

    results = st.session_state.analysis_results
    if results is None:
        with overview:
            st.info("Ingest logs and run analysis to populate the SOC workspace.")
        return

    results = apply_investigation_state(results)
    filtered = render_filters(results)

    with overview:
        render_kpis(filtered)
        left, right = st.columns([2, 1])
        with left:
            st.plotly_chart(anomaly_timeline(filtered), use_container_width=True)
        with right:
            render_live_alert_feed(filtered)
        st.subheader("High-Risk Queue")
        st.dataframe(
            filtered.sort_values("severity_score", ascending=False).head(100),
            use_container_width=True,
        )

    with detection:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(severity_heatmap(filtered), use_container_width=True)
        with c2:
            st.plotly_chart(feature_correlation_heatmap(filtered), use_container_width=True)
        roc_fig, pr_fig = roc_pr_curves(compute_roc_pr(filtered))
        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(roc_fig, use_container_width=True)
        with c4:
            st.plotly_chart(pr_fig, use_container_width=True)
        st.plotly_chart(attack_pattern_sankey(filtered), use_container_width=True)

    with drift:
        drift_df = compute_drift(filtered, st.session_state.get("drift_baseline"))
        st.plotly_chart(drift_bar(drift_df), use_container_width=True)
        st.dataframe(drift_df, use_container_width=True)

    with intel:
        intel_df = threat_intel_findings(filtered)
        st.plotly_chart(threat_intel_bar(intel_df), use_container_width=True)
        st.dataframe(intel_df, use_container_width=True)

    with investigation:
        st.subheader("Analyst Investigation Workflow")
        queue = filtered.sort_values("severity_score", ascending=False)
        if queue.empty:
            st.info("No alerts in the current filter.")
        else:
            alert_id = st.selectbox("Alert", queue["alert_id"].tolist())
            alert = queue[queue["alert_id"].eq(alert_id)].iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric("Severity", str(alert["severity"]))
            c2.metric("Score", int(alert["severity_score"]))
            c3.metric("Status", str(alert.get("triage_status", "New")))

            st.dataframe(alert.to_frame("value"), use_container_width=True)
            status = st.selectbox(
                "Triage status",
                ["New", "Investigating", "Benign", "Escalated", "Closed"],
                index=["New", "Investigating", "Benign", "Escalated", "Closed"].index(
                    st.session_state.investigation_status.get(alert_id, "New")
                ),
            )
            note = st.text_area(
                "Analyst notes / comments",
                value=st.session_state.analyst_notes.get(alert_id, ""),
                height=160,
            )
            if st.button("Save Investigation Update"):
                st.session_state.analyst_notes[alert_id] = note
                st.session_state.investigation_status[alert_id] = status
                st.success("Investigation update saved.")

        st.subheader("Exportable Reports")
        st.download_button(
            "Download Filtered CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="soc_anomaly_results.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download Investigation Report JSON",
            data=build_report_payload(filtered, st.session_state.analyst_notes).encode("utf-8"),
            file_name="soc_investigation_report.json",
            mime="application/json",
        )


if __name__ == "__main__":
    main()
