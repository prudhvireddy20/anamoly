from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_curve


SEVERITY_ORDER = ["Critical", "High", "Medium", "Low", "Normal"]


def ensure_event_time(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    candidates = ["timestamp", "time", "event_time", "datetime", "@timestamp"]
    for col in candidates:
        if col in out.columns:
            parsed = pd.to_datetime(out[col], errors="coerce")
            if parsed.notna().any():
                out["event_time"] = parsed.fillna(method="ffill").fillna(pd.Timestamp.utcnow())
                return out

    out["event_time"] = pd.Timestamp.utcnow() - pd.to_timedelta(
        np.arange(len(out))[::-1], unit="s"
    )
    return out


def add_security_enrichment(results: pd.DataFrame) -> pd.DataFrame:
    out = ensure_event_time(results)
    score = pd.to_numeric(out.get("anomaly_score", 0), errors="coerce").fillna(0).clip(0, 1)
    out["severity_score"] = np.round(score * 100).astype(int)
    out["severity"] = pd.cut(
        out["severity_score"],
        bins=[-1, 20, 50, 75, 90, 100],
        labels=["Normal", "Low", "Medium", "High", "Critical"],
    ).astype(str)

    if "prediction_binary" in out.columns:
        out.loc[out["prediction_binary"].astype(int).eq(0), "severity"] = "Normal"

    out["alert_id"] = ["ALRT-" + str(i + 1).zfill(6) for i in range(len(out))]
    out["triage_status"] = "New"
    out["recommended_action"] = out.apply(_recommended_action, axis=1)
    return out


def _recommended_action(row: pd.Series) -> str:
    severity = str(row.get("severity", "Normal"))
    proto = str(row.get("proto", "")).lower()
    state = str(row.get("state", "")).upper()
    if severity == "Critical":
        return "Contain source, preserve evidence, escalate to incident lead"
    if severity == "High":
        return "Validate host/session, correlate with firewall and identity logs"
    if state in {"INT", "RST"} and proto in {"tcp", "udp"}:
        return "Check denied/reset traffic burst and source reputation"
    if severity == "Medium":
        return "Review related events and compare with baseline behavior"
    return "Monitor"


def apply_filters(
    df: pd.DataFrame,
    severities: Iterable[str],
    predictions: Iterable[str],
    proto_values: Iterable[str],
    state_values: Iterable[str],
    score_range: Tuple[float, float],
) -> pd.DataFrame:
    out = df.copy()
    if severities:
        out = out[out["severity"].isin(list(severities))]
    if predictions and "prediction" in out.columns:
        out = out[out["prediction"].isin(list(predictions))]
    if proto_values and "proto" in out.columns:
        out = out[out["proto"].astype(str).isin(list(proto_values))]
    if state_values and "state" in out.columns:
        out = out[out["state"].astype(str).isin(list(state_values))]
    out = out[
        pd.to_numeric(out["anomaly_score"], errors="coerce").fillna(0).between(
            score_range[0], score_range[1]
        )
    ]
    return out


def compute_kpis(df: pd.DataFrame) -> Dict[str, object]:
    total = len(df)
    anomalies = int(df.get("prediction_binary", pd.Series(dtype=int)).astype(int).sum()) if total else 0
    critical = int(df.get("severity", pd.Series(dtype=str)).eq("Critical").sum()) if total else 0
    high = int(df.get("severity", pd.Series(dtype=str)).eq("High").sum()) if total else 0
    avg_score = float(pd.to_numeric(df.get("anomaly_score", 0), errors="coerce").fillna(0).mean()) if total else 0.0
    return {
        "total": total,
        "anomalies": anomalies,
        "anomaly_rate": (anomalies / total * 100) if total else 0.0,
        "critical": critical,
        "high": high,
        "avg_score": avg_score,
    }


def compute_roc_pr(df: pd.DataFrame) -> Optional[Dict[str, object]]:
    if df.empty:
        return None
    if "label" not in df.columns:
        return None
    y_true = pd.to_numeric(df["label"], errors="coerce")
    y_score = pd.to_numeric(df["anomaly_score"], errors="coerce")
    valid = y_true.notna() & y_score.notna()
    y_true = y_true[valid].astype(int)
    y_score = y_score[valid]
    if y_true.nunique() < 2:
        return None

    fpr, tpr, _ = roc_curve(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    return {
        "roc": pd.DataFrame({"fpr": fpr, "tpr": tpr}),
        "pr": pd.DataFrame({"recall": recall, "precision": precision}),
        "roc_auc": float(auc(fpr, tpr)),
        "pr_auc": float(auc(recall, precision)),
    }


def compute_drift(current: pd.DataFrame, baseline: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    numeric = current.select_dtypes(include=[np.number]).copy()
    numeric = numeric.drop(columns=["prediction_binary", "severity_score"], errors="ignore")
    if numeric.empty:
        return pd.DataFrame(columns=["feature", "current_mean", "baseline_mean", "drift_score"])

    if baseline is None or baseline.empty:
        midpoint = max(len(numeric) // 2, 1)
        baseline_numeric = numeric.iloc[:midpoint]
        current_numeric = numeric.iloc[midpoint:] if midpoint < len(numeric) else numeric
    else:
        baseline_numeric = baseline.select_dtypes(include=[np.number])
        current_numeric = numeric

    rows = []
    for col in numeric.columns:
        current_mean = float(pd.to_numeric(current_numeric[col], errors="coerce").mean())
        baseline_mean = float(pd.to_numeric(baseline_numeric[col], errors="coerce").mean())
        baseline_std = float(pd.to_numeric(baseline_numeric[col], errors="coerce").std() or 0)
        drift_score = abs(current_mean - baseline_mean) / (baseline_std + 1e-9)
        rows.append(
            {
                "feature": col,
                "current_mean": current_mean,
                "baseline_mean": baseline_mean,
                "drift_score": min(float(drift_score), 999.0),
            }
        )
    return pd.DataFrame(rows).sort_values("drift_score", ascending=False)


def threat_intel_findings(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["indicator", "matches", "confidence"])

    state = df["state"].astype(str).str.upper() if "state" in df else pd.Series("", index=df.index)
    proto = df["proto"].astype(str) if "proto" in df else pd.Series("", index=df.index)
    sbytes = pd.to_numeric(df["sbytes"], errors="coerce").fillna(0) if "sbytes" in df else pd.Series(0, index=df.index)
    sbytes_threshold = sbytes.quantile(0.95) if len(sbytes) else 0

    rows = []
    checks = [
        ("TCP reset/interrupt burst", state.isin(["RST", "INT"])),
        ("High byte-volume anomaly", sbytes > sbytes_threshold),
        ("Rare protocol activity", proto.isin(_rare_values(df, "proto")) if "proto" in df else pd.Series(False, index=df.index)),
        ("Critical score concentration", df["severity"].eq("Critical")),
    ]
    for name, mask in checks:
        count = int(mask.sum())
        if count:
            rows.append({"indicator": name, "matches": count, "confidence": min(95, 55 + count * 5)})
    return pd.DataFrame(rows)


def _rare_values(df: pd.DataFrame, col: str) -> List[str]:
    counts = df[col].astype(str).value_counts(normalize=True)
    return counts[counts <= 0.02].index.tolist()


def build_report_payload(df: pd.DataFrame, notes: Dict[str, str]) -> str:
    kpis = compute_kpis(df)
    top_alerts = df.sort_values("severity_score", ascending=False).head(25).to_dict(orient="records")
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "kpis": kpis,
        "top_alerts": top_alerts,
        "analyst_notes": notes,
    }
    return json.dumps(payload, indent=2, default=str)
