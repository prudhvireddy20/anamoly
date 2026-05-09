# SOC Anomaly Analytics Platform

This project includes a Streamlit SOC-style dashboard to analyze uploaded logs with your trained LSTM model, parse raw firewall/application logs, and support analyst triage workflows.

## 1. Use the local virtual environment

```bash
cd /home/prudhvi/Documents/anamoly_main
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

## 2. Export model artifacts from Colab

Run `colab_export_artifacts.py` in your Colab notebook session (after training), then copy the generated `artifacts/` folder into this project.

Expected files:
- `artifacts/anomaly_lstm.keras` (or `artifacts/anomaly_lstm.h5`)
- `artifacts/scaler_auth_features.pkl`
- `artifacts/category_maps.json`
- `artifacts/metadata.json`

## 3. Run dashboard

```bash
cd /home/prudhvi/Documents/anamoly_main
. .venv/bin/activate
streamlit run app.py
```

## 4. Upload logs

Your CSV should include these columns:

`dur, proto, state, spkts, dpkts, sbytes, dbytes, rate, sload, dload, sloss, dloss, sinpkt, dinpkt, sjit, djit, tcprtt, synack, ackdat`

Dashboard output:
- anomaly score per row
- predicted label (`Anomaly` / `Normal`)
- aggregate counts and bar chart
- downloadable results CSV

## SOC dashboard architecture

- `app.py`: Streamlit SOC workspace, ingestion, filters, triage workflow, exports
- `log_orchestrator.py`: raw-log parsers and semantic decoders
- `soc_analytics.py`: severity scoring, drift, ROC/PR, threat intel matching, report payloads
- `soc_charts.py`: reusable Plotly visualization components

## SOC analytics features

- KPI panels for events, anomalies, anomaly rate, severity, and mean score
- Interactive anomaly timeline
- Severity and feature heatmaps
- ROC and precision-recall curves when uploaded data includes `label`
- Drift monitoring against previous analyzed batch or current-batch split
- Threat intelligence panel based on local indicator rules
- Attack pattern Sankey flow (`proto -> state -> severity`)
- Real-time alert feed with optional auto-refresh
- Analyst workflow with alert selection, triage status, notes/comments
- Exportable CSV and JSON investigation reports
- Dark-mode SOC theme

## Log integration options

The dashboard supports two ingestion modes:

1. Structured CSV:
- upload CSV already containing model feature columns (`dur, proto, state, ...`)

2. Raw Firewall/Application Logs:
- choose decoder:
  - `auto`: parser auto-detection + semantic normalization
  - `firewall_common`: optimized mapping for firewall-style logs
  - `application_common`: optimized mapping for application/event logs
  - `key_value`: lines like `proto=tcp state=CON sbytes=120 dbytes=40 ...`
  - `json_lines`: one JSON object per line
  - `csv`: arbitrary CSV column names
  - `custom`: upload decoder JSON to map source fields to trained features

The orchestrator parses records, applies decoders, matches semantic variants (`protocol`, `action`, status words, protocol numbers), derives missing features (rate/load/interpacket), and reports source/final feature coverage before scoring.

### Custom decoder JSON template

```json
{
  "parser_type": "key_value",
  "field_map": {
    "protocol": "proto",
    "action": "state",
    "src_bytes": "sbytes",
    "dst_bytes": "dbytes",
    "duration_sec": "dur"
  },
  "defaults": {
    "state": "CON"
  },
  "value_maps": {
    "proto": {
      "6": "tcp",
      "17": "udp"
    },
    "state": {
      "ALLOW": "CON",
      "BLOCK": "INT"
    }
  }
}
```

Sample decoder files are available in `decoder_templates/`.

## Demo mode (no artifacts)

If artifacts are missing, the app still runs in `Demo` mode:
- statistical scoring on uploaded numeric fields
- percentile-based anomaly flagging
- same visualization and CSV export flow

This mode is only for UI/testing. For real predictions, add model artifacts.
