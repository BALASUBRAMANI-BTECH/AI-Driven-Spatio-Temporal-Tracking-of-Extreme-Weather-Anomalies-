# Sample Datasets

This directory contains **small, representative, safe-to-publish slices** of pipeline outputs across Modules 1–7 so visitors can inspect schemas, values, and report structures without committing large raw data files, local SQLite databases, or heavy HTML visualizations.

All absolute local file paths have been scrubbed from the JSON reports.

| File | Source Module | Description |
| :--- | :--- | :--- |
| `sample_locations.json` | Config / Module 1 | The 6 monitored Indian city stations with coordinates and climate zones. |
| `sample_historical_weather.csv` | Module 1 | Representative historical weather slice (12 rows/location, 72 rows total). |
| `sample_forecast_weather.csv` | Module 1 | Representative 7-day forecast weather slice (12 rows/location, 72 rows total). |
| `sample_anomaly_model_comparison.csv` | Module 4 | Full comparison metrics for Isolation Forest, Local Outlier Factor, and One-Class SVM. |
| `sample_detected_anomalies.csv` | Module 4 | Top-scoring detected anomaly rows per location (48 rows total). |
| `sample_anomaly_detection_report.json` | Module 4 | Summary metadata, severity counts, and model artifacts report (paths normalized). |
| `sample_anomaly_clusters.csv` | Module 5 | Spatial clustering summary produced by DBSCAN-style clustering. |
| `sample_anomaly_tracks.csv` | Module 5 | Sample spatio-temporal anomaly tracks per location (40 rows total). |
| `sample_forecast_summary.csv` | Module 6 | Per-location 7-day forecast summary and risk overview. |
| `sample_historical_comparison.csv` | Module 6 | Forecast-vs-historical baseline deviation metrics. |
| `sample_risk_assessment_results.csv` | Module 7 | Highest-risk assessment rows per location (48 rows total). |
| `sample_generated_alerts.csv` | Module 7 | Top generated weather advisory alerts per location (30 rows total). |
| `sample_risk_summary.json` | Module 7 | Risk category distribution and alert generation summary (paths normalized). |

> **Note:** Full runtime datasets under `data/raw/` and `data/processed/` are excluded via `.gitignore`. Run the pipeline scripts documented in [docs/PIPELINE.md](../docs/PIPELINE.md) to regenerate fresh datasets and interactive visualizations locally.
