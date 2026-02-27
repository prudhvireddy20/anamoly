from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd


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


@dataclass
class DecoderSpec:
    parser_type: str
    field_map: Dict[str, str]
    defaults: Dict[str, Any]
    value_maps: Dict[str, Dict[str, Any]]


DEFAULT_ALIASES: Dict[str, List[str]] = {
    "dur": ["dur", "duration", "duration_sec", "elapsed", "session_duration", "session_time"],
    "proto": ["proto", "protocol", "protocol_name", "ip_proto", "transport", "l4_proto"],
    "state": ["state", "status", "action", "conn_state", "connection_state", "result", "verdict"],
    "spkts": ["spkts", "src_pkts", "packets_out", "packets_sent", "src_packets"],
    "dpkts": ["dpkts", "dst_pkts", "packets_in", "packets_received", "dst_packets"],
    "sbytes": ["sbytes", "src_bytes", "bytes_out", "sent_bytes", "bytes_sent"],
    "dbytes": ["dbytes", "dst_bytes", "bytes_in", "received_bytes", "bytes_received"],
    "rate": ["rate", "flow_rate", "packet_rate", "pps"],
    "sload": ["sload", "src_load", "load_out"],
    "dload": ["dload", "dst_load", "load_in"],
    "sloss": ["sloss", "src_loss", "loss_out"],
    "dloss": ["dloss", "dst_loss", "loss_in"],
    "sinpkt": ["sinpkt", "src_inter_pkt", "src_interpacket_time"],
    "dinpkt": ["dinpkt", "dst_inter_pkt", "dst_interpacket_time"],
    "sjit": ["sjit", "src_jitter"],
    "djit": ["djit", "dst_jitter"],
    "tcprtt": ["tcprtt", "tcp_rtt", "rtt", "latency", "latency_ms", "round_trip_time"],
    "synack": ["synack", "syn_ack"],
    "ackdat": ["ackdat", "ack_data", "ack_delay"],
}

CANONICAL_PROTO_MAP: Dict[str, str] = {
    "6": "tcp",
    "tcp": "tcp",
    "17": "udp",
    "udp": "udp",
    "1": "icmp",
    "icmp": "icmp",
    "132": "sctp",
    "sctp": "sctp",
    "89": "ospf",
    "ospf": "ospf",
    "47": "gre",
    "gre": "gre",
}

CANONICAL_STATE_MAP: Dict[str, str] = {
    "allow": "CON",
    "accept": "CON",
    "pass": "CON",
    "success": "CON",
    "ok": "CON",
    "established": "CON",
    "connected": "CON",
    "open": "CON",
    "drop": "INT",
    "deny": "INT",
    "denied": "INT",
    "block": "INT",
    "blocked": "INT",
    "reject": "INT",
    "fail": "INT",
    "failed": "INT",
    "error": "INT",
    "timeout": "INT",
    "reset": "RST",
    "rst": "RST",
    "fin": "FIN",
    "close": "FIN",
    "closed": "FIN",
    "req": "REQ",
    "request": "REQ",
}

BUILTIN_DECODER_PROFILES: Dict[str, Dict[str, Any]] = {
    "auto": {
        "parser_type": "auto",
        "field_map": {},
        "defaults": {},
        "value_maps": {},
    },
    "key_value": {
        "parser_type": "key_value",
        "field_map": {},
        "defaults": {},
        "value_maps": {},
    },
    "json_lines": {
        "parser_type": "json_lines",
        "field_map": {},
        "defaults": {},
        "value_maps": {},
    },
    "csv": {
        "parser_type": "csv",
        "field_map": {},
        "defaults": {},
        "value_maps": {},
    },
    "firewall_common": {
        "parser_type": "auto",
        "field_map": {
            "src_packets": "spkts",
            "dst_packets": "dpkts",
            "src_bytes": "sbytes",
            "dst_bytes": "dbytes",
            "duration_sec": "dur",
            "proto_num": "proto",
            "protocol": "proto",
            "action": "state",
            "verdict": "state",
            "latency_ms": "tcprtt",
        },
        "defaults": {"state": "CON"},
        "value_maps": {
            "state": {"ALLOW": "CON", "ACCEPT": "CON", "DROP": "INT", "DENY": "INT"},
            "proto": {"6": "tcp", "17": "udp", "1": "icmp"},
        },
    },
    "application_common": {
        "parser_type": "auto",
        "field_map": {
            "session_time": "dur",
            "transport": "proto",
            "connection_state": "state",
            "bytes_sent": "sbytes",
            "bytes_received": "dbytes",
            "packets_sent": "spkts",
            "packets_received": "dpkts",
            "latency_ms": "tcprtt",
            "status": "state",
            "result": "state",
        },
        "defaults": {"state": "CON"},
        "value_maps": {
            "state": {"ok": "CON", "success": "CON", "error": "INT", "failed": "INT"},
        },
    },
}

KEY_VALUE_PATTERN = re.compile(r'([A-Za-z0-9_.-]+)\s*(?:=|:)\s*(".*?"|\'.*?\'|[^,\s]+)')


def _to_text(content: bytes) -> str:
    return content.decode("utf-8", errors="replace")


def _normalize_keys(record: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in record.items():
        out[str(key).strip().lower()] = value
    return out


def _parse_json_lines(text: str) -> Tuple[List[Dict[str, Any]], int]:
    compact = text.strip()
    if compact:
        try:
            payload = json.loads(compact)
            if isinstance(payload, list):
                records = [x for x in payload if isinstance(x, dict)]
                return records, max(len(payload) - len(records), 0)
            if isinstance(payload, dict):
                for key in ("records", "logs", "events", "items", "data"):
                    value = payload.get(key)
                    if isinstance(value, list):
                        records = [x for x in value if isinstance(x, dict)]
                        return records, max(len(value) - len(records), 0)
                return [payload], 0
        except json.JSONDecodeError:
            pass

    records: List[Dict[str, Any]] = []
    errors = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                records.append(obj)
            else:
                errors += 1
        except json.JSONDecodeError:
            errors += 1
    return records, errors


def _parse_key_value_lines(text: str) -> Tuple[List[Dict[str, Any]], int]:
    records: List[Dict[str, Any]] = []
    errors = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        matches = KEY_VALUE_PATTERN.findall(line)
        if not matches:
            errors += 1
            continue
        record = {}
        for key, value in matches:
            cleaned = value.strip().strip('"').strip("'")
            record[key] = cleaned
        records.append(record)
    return records, errors


def _parse_csv_records(text: str) -> Tuple[List[Dict[str, Any]], int]:
    try:
        df = pd.read_csv(io.StringIO(text))
    except Exception:
        return [], 1
    return df.to_dict(orient="records"), 0


def _parse_by_type(text: str, parser_type: str) -> Tuple[List[Dict[str, Any]], int]:
    if parser_type == "json_lines":
        return _parse_json_lines(text)
    if parser_type == "key_value":
        return _parse_key_value_lines(text)
    if parser_type == "csv":
        return _parse_csv_records(text)
    raise ValueError(f"Unsupported parser type: {parser_type}")


def _auto_detect_records(text: str) -> Tuple[List[Dict[str, Any]], int, str]:
    candidates = []
    for parser_type in ("json_lines", "key_value", "csv"):
        records, errors = _parse_by_type(text, parser_type)
        score = (len(records), -errors)
        candidates.append((score, parser_type, records, errors))

    candidates.sort(reverse=True, key=lambda x: x[0])
    _, parser_type, records, errors = candidates[0]
    return records, errors, parser_type


def _build_reverse_alias_map(field_map: Optional[Dict[str, str]] = None) -> Dict[str, List[str]]:
    reverse = {target: list(DEFAULT_ALIASES.get(target, [target])) for target in AUTH_FEATURES}
    if field_map:
        for source, target in field_map.items():
            target = str(target).strip()
            source = str(source).strip().lower()
            if target in reverse and source not in reverse[target]:
                reverse[target].append(source)
    return reverse


def _normalize_semantic_value(feature: str, value: Any) -> Any:
    if value is None:
        return None
    raw = str(value).strip()
    if raw == "":
        return None
    token = raw.lower()
    if feature == "proto":
        if token in CANONICAL_PROTO_MAP:
            return CANONICAL_PROTO_MAP[token]
        return token
    if feature == "state":
        if token in CANONICAL_STATE_MAP:
            return CANONICAL_STATE_MAP[token]
        return raw.upper()
    return value


def _coerce_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _derive_missing_features(df: pd.DataFrame) -> pd.DataFrame:
    numeric_features = [f for f in AUTH_FEATURES if f not in {"proto", "state"}]
    df = _coerce_numeric(df, numeric_features)

    dur = df["dur"].where(df["dur"] > 0)

    if "rate" in df.columns:
        mask = df["rate"].isna() & dur.notna()
        total_pkts = df["spkts"].fillna(0) + df["dpkts"].fillna(0)
        df.loc[mask, "rate"] = (total_pkts / dur).where(mask)

    if "sload" in df.columns:
        mask = df["sload"].isna() & dur.notna() & df["sbytes"].notna()
        df.loc[mask, "sload"] = (df["sbytes"] / dur).where(mask)

    if "dload" in df.columns:
        mask = df["dload"].isna() & dur.notna() & df["dbytes"].notna()
        df.loc[mask, "dload"] = (df["dbytes"] / dur).where(mask)

    if "sinpkt" in df.columns:
        mask = df["sinpkt"].isna() & dur.notna() & df["spkts"].fillna(0).gt(0)
        df.loc[mask, "sinpkt"] = (dur / df["spkts"]).where(mask)

    if "dinpkt" in df.columns:
        mask = df["dinpkt"].isna() & dur.notna() & df["dpkts"].fillna(0).gt(0)
        df.loc[mask, "dinpkt"] = (dur / df["dpkts"]).where(mask)

    if "tcprtt" in df.columns:
        mask = df["tcprtt"].isna() & df["synack"].notna() & df["ackdat"].notna()
        df.loc[mask, "tcprtt"] = (df["synack"] + df["ackdat"]).where(mask)

    # Reasonable default for packet loss when source logs do not expose it.
    for loss_col in ("sloss", "dloss"):
        if loss_col in df.columns:
            df[loss_col] = df[loss_col].fillna(0)

    # Default common connection state if none was parsed.
    if "state" in df.columns:
        df["state"] = df["state"].fillna("CON")
    return df


def _extract_features(
    records: Iterable[Dict[str, Any]],
    field_map: Optional[Dict[str, str]] = None,
    defaults: Optional[Dict[str, Any]] = None,
    value_maps: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    reverse_alias_map = _build_reverse_alias_map(field_map)
    defaults = defaults or {}
    value_maps = value_maps or {}

    rows: List[Dict[str, Any]] = []
    hit_count = {f: 0 for f in AUTH_FEATURES}

    for rec in records:
        source = _normalize_keys(rec)
        out: Dict[str, Any] = {}
        for feature in AUTH_FEATURES:
            value = None
            for source_key in reverse_alias_map[feature]:
                if source_key in source:
                    value = source[source_key]
                    hit_count[feature] += 1
                    break

            if value is None and feature in defaults:
                value = defaults[feature]

            if value is not None and feature in value_maps:
                direct = value_maps[feature].get(str(value))
                lower = value_maps[feature].get(str(value).lower())
                if direct is not None:
                    value = direct
                elif lower is not None:
                    value = lower

            value = _normalize_semantic_value(feature, value)
            out[feature] = value
        rows.append(out)

    df = pd.DataFrame(rows)
    for feature in AUTH_FEATURES:
        if feature not in df.columns:
            df[feature] = None

    source_coverage = {f: (hit_count[f] / max(len(df), 1)) for f in AUTH_FEATURES}
    df = _derive_missing_features(df[AUTH_FEATURES].copy())
    final_coverage = {f: float(df[f].notna().mean()) for f in AUTH_FEATURES}

    meta = {
        "rows_parsed": int(len(df)),
        "feature_coverage_ratio_source": source_coverage,
        "feature_coverage_ratio_final": final_coverage,
        "features_below_25pct_coverage": [f for f, c in final_coverage.items() if c < 0.25],
    }
    return df[AUTH_FEATURES], meta


def load_decoder_spec_from_json(text: str) -> DecoderSpec:
    raw = json.loads(text)
    parser_type = str(raw.get("parser_type", "")).strip().lower()
    if parser_type not in {"auto", "json_lines", "key_value", "csv"}:
        raise ValueError("decoder parser_type must be one of: auto, json_lines, key_value, csv")

    field_map = raw.get("field_map", {})
    defaults = raw.get("defaults", {})
    value_maps = raw.get("value_maps", {})

    if not isinstance(field_map, dict) or not isinstance(defaults, dict) or not isinstance(value_maps, dict):
        raise ValueError("field_map/defaults/value_maps must be JSON objects")

    return DecoderSpec(
        parser_type=parser_type,
        field_map={str(k).lower(): str(v) for k, v in field_map.items()},
        defaults=defaults,
        value_maps=value_maps,
    )


def decode_logs_with_orchestrator(
    content: bytes,
    decoder_name: str,
    custom_decoder_spec: Optional[DecoderSpec] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    decoder_name = decoder_name.lower().strip()
    text = _to_text(content)

    if decoder_name == "custom":
        if custom_decoder_spec is None:
            raise ValueError("Custom decoder selected but no decoder spec was provided.")
        parser_type = custom_decoder_spec.parser_type
        field_map = custom_decoder_spec.field_map
        defaults = custom_decoder_spec.defaults
        value_maps = custom_decoder_spec.value_maps
    else:
        profile = BUILTIN_DECODER_PROFILES.get(decoder_name)
        if profile is None:
            raise ValueError(f"Unknown decoder: {decoder_name}")
        parser_type = str(profile["parser_type"])
        field_map = dict(profile.get("field_map", {}))
        defaults = dict(profile.get("defaults", {}))
        value_maps = dict(profile.get("value_maps", {}))

    if parser_type == "auto":
        records, parse_errors, detected = _auto_detect_records(text)
        parser_used = detected
    else:
        records, parse_errors = _parse_by_type(text, parser_type)
        parser_used = parser_type

    if not records:
        raise ValueError("No log records could be parsed from the input file.")

    df, feature_meta = _extract_features(
        records,
        field_map=field_map,
        defaults=defaults,
        value_maps=value_maps,
    )
    meta = {
        "decoder": decoder_name,
        "parser_type": parser_used,
        "records_detected": len(records),
        "parse_errors": int(parse_errors),
        **feature_meta,
    }
    return df, meta
