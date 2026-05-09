from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


SOC_TEMPLATE = "plotly_dark"
SEVERITY_COLORS = {
    "Critical": "#ff4757",
    "High": "#ff7f50",
    "Medium": "#ffa502",
    "Low": "#2ed573",
    "Normal": "#70a1ff",
}


def _layout(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template=SOC_TEMPLATE,
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#d7dde8"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def anomaly_timeline(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No events match the current filters", showarrow=False)
        return _layout(fig, 380)
    work = df.copy()
    work["event_minute"] = pd.to_datetime(work["event_time"]).dt.floor("min")
    grouped = (
        work.groupby(["event_minute", "severity"], observed=False)
        .size()
        .reset_index(name="events")
    )
    fig = px.area(
        grouped,
        x="event_minute",
        y="events",
        color="severity",
        color_discrete_map=SEVERITY_COLORS,
        title="Interactive Anomaly Timeline",
    )
    return _layout(fig, 380)


def severity_heatmap(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No events match the current filters", showarrow=False)
        return _layout(fig, 380)
    work = df.copy()
    work["hour"] = pd.to_datetime(work["event_time"]).dt.hour
    work["day"] = pd.to_datetime(work["event_time"]).dt.day_name()
    pivot = pd.pivot_table(
        work,
        index="day",
        columns="hour",
        values="severity_score",
        aggfunc="mean",
        fill_value=0,
    )
    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale=["#111827", "#1e90ff", "#ffa502", "#ff4757"],
        title="Severity Heatmap",
        labels=dict(color="Avg severity"),
    )
    return _layout(fig, 380)


def feature_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    numeric = df.select_dtypes(include=[np.number]).drop(columns=["prediction_binary"], errors="ignore")
    if numeric.shape[1] < 2:
        fig = go.Figure()
        fig.add_annotation(text="Need at least two numeric features", showarrow=False)
        return _layout(fig, 320)
    corr = numeric.corr(numeric_only=True).fillna(0)
    fig = px.imshow(
        corr,
        color_continuous_scale=["#ff4757", "#1f2937", "#2ed573"],
        zmin=-1,
        zmax=1,
        title="Feature Correlation Heatmap",
    )
    return _layout(fig, 460)


def roc_pr_curves(metrics: dict | None) -> tuple[go.Figure, go.Figure]:
    if metrics is None:
        roc = go.Figure()
        pr = go.Figure()
        roc.add_annotation(text="Upload data with label column to compute ROC", showarrow=False)
        pr.add_annotation(text="Upload data with label column to compute PR curve", showarrow=False)
        return _layout(roc, 330), _layout(pr, 330)

    roc = px.line(metrics["roc"], x="fpr", y="tpr", title=f"ROC Curve (AUC {metrics['roc_auc']:.3f})")
    roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash")))
    pr = px.line(metrics["pr"], x="recall", y="precision", title=f"Precision-Recall Curve (AUC {metrics['pr_auc']:.3f})")
    return _layout(roc, 330), _layout(pr, 330)


def drift_bar(drift_df: pd.DataFrame) -> go.Figure:
    if drift_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No numeric features available for drift monitoring", showarrow=False)
        return _layout(fig, 330)
    top = drift_df.head(12)
    fig = px.bar(
        top,
        x="drift_score",
        y="feature",
        orientation="h",
        color="drift_score",
        color_continuous_scale=["#2ed573", "#ffa502", "#ff4757"],
        title="Feature Drift Monitor",
    )
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 360)


def attack_pattern_sankey(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No events match the current filters", showarrow=False)
        return _layout(fig, 430)
    work = df.copy()
    for col in ("proto", "state", "severity"):
        if col not in work.columns:
            work[col] = "unknown"

    proto = work["proto"].astype(str).fillna("unknown")
    state = work["state"].astype(str).fillna("unknown")
    severity = work["severity"].astype(str).fillna("unknown")
    links_df = pd.concat(
        [
            pd.DataFrame({"source": proto, "target": state}),
            pd.DataFrame({"source": state, "target": severity}),
        ],
        ignore_index=True,
    )
    links = links_df.value_counts(["source", "target"]).reset_index(name="value")
    labels = pd.Index(pd.concat([links["source"], links["target"]]).unique())
    idx = {label: i for i, label in enumerate(labels)}
    fig = go.Figure(
        data=[
            go.Sankey(
                node=dict(label=labels.tolist(), pad=12, thickness=14, color="#1e90ff"),
                link=dict(
                    source=links["source"].map(idx),
                    target=links["target"].map(idx),
                    value=links["value"],
                    color="rgba(112,161,255,0.25)",
                ),
            )
        ]
    )
    fig.update_layout(title="Attack Pattern Flow")
    return _layout(fig, 430)


def threat_intel_bar(intel_df: pd.DataFrame) -> go.Figure:
    if intel_df.empty:
        fig = go.Figure()
        fig.add_annotation(text="No local threat indicators matched this batch", showarrow=False)
        return _layout(fig, 280)
    fig = px.bar(
        intel_df,
        x="matches",
        y="indicator",
        color="confidence",
        orientation="h",
        color_continuous_scale=["#2ed573", "#ffa502", "#ff4757"],
        title="Threat Intelligence Matches",
    )
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, 320)
