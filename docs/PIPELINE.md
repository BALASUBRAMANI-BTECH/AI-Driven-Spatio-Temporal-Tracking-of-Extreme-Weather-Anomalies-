# Pipeline Execution Guide (Modules 1–8)

This document explains how the complete end-to-end weather anomaly tracking pipeline operates, the data flow between modules, and the exact commands to run each module individually.

## End-to-End Execution Order

```text
Module 1 (main.py)
  └─▶ data/processed/historical_weather.csv (+ .nc)
  └─▶ data/processed/forecast_weather.csv (+ .nc)
        │
        ▼
Module 2 (run_preprocessing.py)
  └─▶ data/processed/cleaned_weather_data.csv
  └─▶ data/processed/ml_ready_weather_data.csv
  └─▶ data/processed/preprocessing_artifacts/*.joblib
  └─▶ data/processed/reports/data_quality_report.{json,md}
        │
        ▼
Module 3 (run_feature_extraction.py)
  └─▶ data/processed/extracted_weather_features.csv
  └─▶ data/processed/feature_dictionary.csv
  └─▶ data/processed/feature_reports/*
        │
        ▼
Module 4 (run_anomaly_detection.py)
  └─▶ models/anomaly_detection/{isolation_forest,local_outlier_factor,one_class_svm}.joblib
  └─▶ data/processed/detected_weather_anomalies.csv
  └─▶ data/processed/anomaly_model_comparison.csv
  └─▶ data/processed/anomaly_detection_report.json
        │
        ▼
Module 5 (run_spatiotemporal_tracking.py)
  └─▶ data/processed/spatiotemporal/anomaly_tracks.csv
  └─▶ data/processed/spatiotemporal/anomaly_clusters.csv
  └─▶ data/processed/spatiotemporal/tracking_summary.json
  └─▶ data/processed/spatiotemporal/visualizations/*
        │
        ▼
Module 6 (run_forecast_analysis.py)
  └─▶ data/processed/forecast_analysis/forecast_anomalies.csv
  └─▶ data/processed/forecast_analysis/forecast_summary.csv
  └─▶ data/processed/forecast_analysis/historical_comparison.csv
  └─▶ data/processed/forecast_analysis/forecast_risk_report.json
  └─▶ data/processed/forecast_analysis/visualizations/*
        │
        ▼
Module 7 (run_risk_assessment.py)
  └─▶ data/processed/risk_assessment/weather_risk.db (or PostgreSQL via DATABASE_URL)
  └─▶ data/processed/risk_assessment/risk_assessment_results.csv
  └─▶ data/processed/risk_assessment/generated_alerts.csv
  └─▶ data/processed/risk_assessment/risk_summary.json
  └─▶ data/processed/risk_assessment/reports/*
        │
        ▼
Module 8 (run_dashboard_backend.py + frontend/)
  └─▶ Unified FastAPI REST API (http://127.0.0.1:8000)
  └─▶ React + Vite Interactive Dashboard (http://127.0.0.1:5173)
```

---

## Module-by-Module Commands

Activate your virtual environment first and ensure `.env` is configured from `.env.example`.

### Module 1: Weather Data Collection (`src/data_collection/`)
Collects 9 hourly/daily meteorological parameters from Open-Meteo Forecast & Historical Archive APIs (plus optional ECMWF/ERA5 NetCDF ingestion).

```bash
python main.py
```

Common options:
```bash
python main.py --forecast-days 7 --historical-start 2026-11-01 --historical-end 2026-11-30
python main.py --era5-netcdf path/to/era5_data.nc
python main.py --skip-historical
python main.py --no-netcdf-export
```

### Module 2: Weather Data Preprocessing (`src/data_preprocessing/`)
Performs UTC alignment, validation, cleaning, imputation, outlier flagging, feature scaling, location encoding, and generates data quality reports.

```bash
python run_preprocessing.py
```

Optional flags can be inspected with:
```bash
python run_preprocessing.py --help
```

### Module 3: Weather Feature Extraction (`src/feature_extraction/`)
Extracts 68 meteorological, temporal (rolling windows, diurnal/cyclical), spatial (network means, IDW neighbor gradients), and statistical (Z-scores, IQR scores) features.

```bash
python run_feature_extraction.py
```

Inspect CLI options with `python run_feature_extraction.py --help`.

### Module 4: AI-Based Weather Anomaly Detection (`src/anomaly_detection/`)
Trains and compares three unsupervised anomaly detection models using a chronological 80/20 historical split plus unseen forecast evaluation:
- **Isolation Forest** (primary model)
- **Local Outlier Factor** (`novelty=True`)
- **One-Class SVM** (RBF kernel)

Applies physical meteorological hazard thresholds so benign statistical outliers are separated from actionable Moderate/Severe/Extreme weather hazards.

```bash
python run_anomaly_detection.py
```

Inspect CLI options (`--input`, `--contamination`, etc.) with `python run_anomaly_detection.py --help`.

### Module 5: Spatio-Temporal Anomaly Tracking (`src/spatiotemporal_tracking/`)
Groups anomalies temporally and spatially, calculates Haversine distances, performs anomaly clustering, builds persistent anomaly tracks, and generates Folium/Plotly/Matplotlib tracking visualizations.

Note: When inputs come from sparse, isolated city stations rather than dense gridded fields, the module explicitly flags `insufficient_spatial_coverage` rather than fabricating storm trajectories.

```bash
python run_spatiotemporal_tracking.py
```

Inspect CLI options (`--input`, `--include-hazards`, etc.) with `python run_spatiotemporal_tracking.py --help`.

### Module 6: Medium-Range Forecast Analysis (`src/forecast_analysis/`)
Runs the trained Module 4 models on the 7-day medium-range forecast, extracts forecast trends, compares against historical baselines, integrates Module 5 tracks, and produces interactive forecast visualizations.

```bash
python run_forecast_analysis.py
```

Inspect CLI options (`--forecast-csv`, `--historical-csv`, etc.) with `python run_forecast_analysis.py --help`.

### Module 7: Risk Assessment and Alert Generation (`src/risk_assessment/`)
Combines outputs from Modules 4, 5, and 6 across four hazard engines (temperature, rainfall, wind, atmospheric pressure) into a 0–100 advisory risk score, persists records to SQLite/PostgreSQL via SQLAlchemy, generates deduplicated alerts, logs in-app notifications (with optional SMTP email delivery), and exports HTML reports.

```bash
python run_risk_assessment.py
```

Inspect CLI options (`--min-alert-score`, `--dataset-filter`, etc.) with `python run_risk_assessment.py --help`.

You can also run the standalone Module 7 API directly:
```bash
uvicorn src.risk_assessment.api:app --host 127.0.0.1 --port 8001
```

### Module 8: Interactive Weather Monitoring Dashboard (`src/dashboard_backend/` + `frontend/`)

**Start Backend API:**
```bash
python run_dashboard_backend.py
```
- API root: `http://127.0.0.1:8000`
- Interactive Swagger docs: `http://127.0.0.1:8000/docs`

**Start Frontend Dashboard (in a second terminal):**
```bash
cd frontend
npm install
npm run dev
```
- Web UI: `http://127.0.0.1:5173`

> **Tip:** To trigger re-synchronization of Module 1–7 outputs into the dashboard database at runtime, click Sync in the UI or call `POST /pipeline/sync` with a valid JWT token.

---

## Running the Automated Test Suite

```bash
pytest -v
```

All unit and integration tests covering Modules 1–8 are located under `tests/`.
