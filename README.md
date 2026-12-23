# AI-Driven Spatio-Temporal Tracking of Extreme Weather Anomalies in Medium-Range Forecasts

An end-to-end, 8-module meteorological analytics platform that collects historical and medium-range forecast data, extracts multi-domain weather features, detects extreme weather anomalies using unsupervised machine learning, tracks anomalies across space and time, evaluates 7-day forecast risks, generates deduplicated advisory alerts, and serves an interactive JWT-authenticated monitoring dashboard.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Abstract](#abstract)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Existing System](#existing-system)
- [Proposed System](#proposed-system)
- [Project Modules (All 8 Modules)](#project-modules-all-8-modules)
- [System Architecture](#system-architecture)
- [Technologies Used](#technologies-used)
- [Project Folder Structure](#project-folder-structure)
- [Sample Datasets](#sample-datasets)
- [Installation Instructions](#installation-instructions)
- [Running the Pipeline & Backend](#running-the-pipeline--backend)
- [Frontend Execution Instructions](#frontend-execution-instructions)
- [API Documentation](#api-documentation)
- [Running Tests](#running-tests)
- [Screenshots](#screenshots)
- [Future Enhancements](#future-enhancements)
- [Disclaimer](#disclaimer)
- [Author Information](#author-information)

---

## Project Overview

Extreme weather events such as heatwaves, intense rainfall, severe wind gusts, and rapid atmospheric pressure drops pose growing risks to public safety, agriculture, and urban infrastructure. This project delivers a modular, production-structured Python and React system covering the complete lifecycle from **Open-Meteo / ERA5 weather ingestion** to **AI anomaly detection, spatio-temporal tracking, risk scoring, alert management, and live dashboard visualization**.

Pre-configured monitoring stations include **Chennai, Coimbatore, Madurai, Bengaluru, Mumbai, and Delhi** (customizable in [`config/locations.json`](config/locations.json)).

---

## Abstract

This project presents an **AI-Driven Spatio-Temporal Tracking System for Extreme Weather Anomalies in Medium-Range Forecasts**. Historical and 7-day forecast data across nine meteorological parameters (`temperature_2m`, `temperature_2m_max`, `temperature_2m_min`, `relative_humidity_2m`, `precipitation`, `wind_speed_10m`, `wind_direction_10m`, `surface_pressure`, and `cloud_cover`) are collected, validated, cleaned, and transformed into 68 engineered meteorological, temporal, spatial, and statistical features. An unsupervised ensemble compares **Isolation Forest** (primary), **Local Outlier Factor**, and **One-Class SVM** using a chronological split to avoid data leakage, paired with physical meteorological hazard thresholds to separate benign statistical outliers from severe hazards. Detected anomalies are grouped into spatial clusters and temporal tracks, evaluated across 7-day forecasts against historical baselines, scored on a 0–100 multi-hazard advisory scale, persisted in SQLite/PostgreSQL with deduplicated alerting, and visualized through a FastAPI + React/Leaflet/Plotly dashboard.

---

## Problem Statement

Traditional weather monitoring workflows rely heavily on static single-variable thresholds and manual inspection of raw forecasts, making it difficult to:

1. Detect **multi-variate extreme weather anomalies** across correlated parameters (temperature, humidity, rainfall, wind, and pressure).
2. Track how anomalous conditions **cluster and persist across locations and forecast lead times**.
3. Separate **statistically unusual but harmless fluctuations** from physically hazardous events.
4. Translate raw model outputs into **prioritized, deduplicated risk alerts** accessible through a unified monitoring interface.

---

## Objectives

- Build an automated, fault-tolerant ingestion pipeline for **historical and medium-range forecast** weather data.
- Standardize, validate, clean, and scale multi-location weather time series while preserving genuine extreme events.
- Engineer comprehensive **meteorological, temporal, spatial, and statistical features** for anomaly modeling.
- Train and compare multiple **unsupervised ML anomaly detection models** with leakage-free chronological evaluation.
- Track anomalies across space and time while transparently reporting **spatial coverage limitations** for sparse city networks.
- Evaluate **7-day medium-range forecasts** against historical baselines to identify emerging risks early.
- Generate **0–100 multi-hazard risk scores and deduplicated alerts** persisted in a relational database with optional SMTP notifications.
- Provide a **secure, interactive web dashboard** for exploration, mapping, filtering, and alert lifecycle management.

---

## Existing System

Conventional monitoring tools often exhibit the following limitations:

- **Single-Threshold Rules:** Static thresholds miss compound anomalies (e.g., rapid pressure drop combined with shifting winds and rising humidity).
- **Disconnected Scripts:** Data collection, modeling, and alerting are frequently run as isolated scripts without a unified database or API.
- **High False-Alarm Noise:** Purely statistical anomaly detectors escalate harmless outliers as severe hazards without domain thresholds.
- **Limited Temporal/Spatial Context:** Point-in-time alerts lack track continuity, clustering, and forecast-vs-historical comparison.
- **Manual Visualization:** Static charts and spreadsheets hinder interactive regional monitoring and alert acknowledgment workflows.

---

## Proposed System

The proposed system addresses these limitations with an **integrated 8-module architecture**:

- **Strict Data Separation:** Historical and forecast datasets are processed and stored independently to prevent leakage.
- **Domain-Aware AI Detection:** Unsupervised ML models (Isolation Forest, LOF, One-Class SVM) are combined with physical hazard thresholds (`Normal`, `Moderate`, `Severe`, `Extreme`).
- **Scientifically Honest Tracking:** Spatio-temporal tracking explicitly checks station density and reports `insufficient_spatial_coverage` instead of fabricating storm trajectories from sparse isolated points.
- **Database-Backed Alert Lifecycle:** SQLAlchemy models persist assessments, deduplicated alerts, status history, and notification logs (in-app + optional SMTP).
- **Unified Full-Stack Delivery:** A JWT-protected FastAPI backend integrates Modules 1–8 and powers a responsive React + Vite + Tailwind + Leaflet + Plotly dashboard.

---

## Project Modules (All 8 Modules)

| # | Module Name | Package / Location | Entry Script | Key Responsibilities |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Weather Data Collection** | [`src/data_collection/`](src/data_collection/) | `main.py` | Open-Meteo Forecast & Archive API integration, optional ECMWF/ERA5 NetCDF loading, validation, UTC normalization, CSV/NetCDF export, status preview report. |
| **2** | **Weather Data Preprocessing** | [`src/data_preprocessing/`](src/data_preprocessing/) | `run_preprocessing.py` | Multi-source loading, cleaning, missing-value imputation, schema validation, scaling (`StandardScaler`/`MinMaxScaler`), location encoding, and data quality reporting. |
| **3** | **Weather Feature Extraction** | [`src/feature_extraction/`](src/feature_extraction/) | `run_feature_extraction.py` | Computes 68 meteorological, temporal (rolling stats, cyclical hours), spatial (IDW neighbor gradients, network deltas), and statistical (Z-score, IQR) features plus validation & plots. |
| **4** | **AI-Based Weather Anomaly Detection** | [`src/anomaly_detection/`](src/anomaly_detection/) | `run_anomaly_detection.py` | Trains & compares Isolation Forest (primary), Local Outlier Factor, and One-Class SVM on chronological 80/20 splits; normalizes scores and applies physical hazard severity classification. |
| **5** | **Spatio-Temporal Anomaly Tracking** | [`src/spatiotemporal_tracking/`](src/spatiotemporal_tracking/) | `run_spatiotemporal_tracking.py` | Haversine distance computation, spatial clustering, temporal association, movement feasibility analysis, track summarization, and interactive Folium/Plotly maps. |
| **6** | **Medium-Range Forecast Analysis** | [`src/forecast_analysis/`](src/forecast_analysis/) | `run_forecast_analysis.py` | Applies trained ML models to 7-day forecasts, analyzes trends, compares forecasts against historical baselines, integrates Module 5 tracks, and produces interactive forecast reports. |
| **7** | **Risk Assessment and Alert Generation** | [`src/risk_assessment/`](src/risk_assessment/) | `run_risk_assessment.py` | Multi-hazard risk engines (temperature, rainfall, wind, atmospheric), 0–100 risk scoring, SQLite/PostgreSQL persistence, alert deduplication, status history, in-app/SMTP notifications, and standalone FastAPI router. |
| **8** | **Interactive Weather Monitoring Dashboard** | [`src/dashboard_backend/`](src/dashboard_backend/) & [`frontend/`](frontend/) | `run_dashboard_backend.py` | Unified JWT-authenticated FastAPI backend integrating Modules 1–8 + React 18/Vite dashboard with Overview, Weather Map, Anomalies, Tracking, Forecast, Risk, Alerts, and Analytics pages. |

For detailed CLI flags, intermediate artifacts, and step-by-step execution instructions, see [`docs/PIPELINE.md`](docs/PIPELINE.md).

---

## System Architecture

```mermaid
flowchart LR
    M1["1. Weather Data Collection<br/>(Open-Meteo / ERA5)"] --> M2["2. Data Preprocessing<br/>(Cleaning & Scaling)"]
    M2 --> M3["3. Feature Extraction<br/>(68 Features)"]
    M3 --> M4["4. AI Anomaly Detection<br/>(IF / LOF / OC-SVM)"]
    M4 --> M5["5. Spatio-Temporal Tracking<br/>(Clustering & Tracks)"]
    M1 --> M6["6. Medium-Range Forecast<br/>Analysis (7-Day)"]
    M4 --> M6
    M5 --> M6
    M4 --> M7["7. Risk Assessment &<br/>Alert Generation"]
    M5 --> M7
    M6 --> M7
    M7 --> DB[("SQLite / PostgreSQL<br/>SQLAlchemy ORM")]
    DB --> M8["8. Unified FastAPI Backend<br/>(JWT Auth + REST API)"]
    M8 --> UI["React + Vite Dashboard<br/>(Leaflet & Plotly)"]
```

---

## Technologies Used

### Backend & Machine Learning
- **Language:** Python 3.10+
- **Data & Scientific Stack:** Pandas, NumPy, SciPy, xarray, h5netcdf, h5py
- **Machine Learning:** scikit-learn (Isolation Forest, Local Outlier Factor, One-Class SVM), Joblib
- **Geospatial & Visualization:** GeoPandas, Shapely, Folium, Plotly, Matplotlib, Seaborn
- **API & Persistence:** FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.0, SQLite (default) / PostgreSQL (`psycopg2-binary`)
- **Security & Config:** PyJWT, bcrypt, python-dotenv, HTTPX, Requests
- **Testing:** pytest (20 module & integration test suites)

### Frontend Dashboard
- **Framework:** React 18, Vite 6, React Router 6
- **Styling & Icons:** Tailwind CSS 3, PostCSS, Autoprefixer, lucide-react
- **Mapping & Charts:** Leaflet, Plotly.js (`plotly.js-dist-min`)
- **HTTP Client:** Axios

---

## Project Folder Structure

```text
weather_anomaly_project/
├── config/                         # Centralized settings & monitored city definitions
│   ├── locations.json
│   ├── locations.py
│   └── settings.py
├── docs/                           # Extended documentation & screenshot placeholders
│   ├── API.md
│   ├── PIPELINE.md
│   └── screenshots/
├── frontend/                       # Module 8 React + Vite + Tailwind web dashboard
│   ├── .env.example
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── postcss.config.js
│   ├── tailwind.config.js
│   ├── vite.config.js
│   └── src/
│       ├── components/             # LeafletWeatherMap, PlotlyChart, RiskBadge, StatCard, etc.
│       ├── hooks/                  # useApiData, useAuth
│       ├── layouts/                # DashboardLayout
│       ├── pages/                  # Overview, Map, Anomalies, Tracking, Forecast, Risk, Alerts, Analytics, Login
│       ├── services/               # apiClient, weatherApi
│       ├── App.jsx
│       ├── index.css
│       └── main.jsx
├── models/
│   └── anomaly_detection/          # Saved pre-trained ML artifacts (IF, LOF, OC-SVM, scorer, config)
├── sample_data/                    # Small, safe-to-publish sample outputs (~320 KB)
│   ├── README.md
│   └── sample_*.{csv,json}
├── src/
│   ├── data_collection/            # Module 1: Open-Meteo / ERA5 ingestion
│   ├── data_preprocessing/         # Module 2: Cleaning, validation, scaling, reports
│   ├── feature_extraction/         # Module 3: 68 meteorological/spatial/temporal/stat features
│   ├── anomaly_detection/          # Module 4: IF, LOF, OC-SVM training & severity classification
│   ├── spatiotemporal_tracking/    # Module 5: Spatial clustering & temporal tracking
│   ├── forecast_analysis/          # Module 6: 7-day forecast anomaly & baseline comparison
│   ├── risk_assessment/            # Module 7: Multi-hazard risk scoring, DB models, alerts & router
│   └── dashboard_backend/          # Module 8: Unified FastAPI app, JWT auth & DB sync service
├── tests/                          # Automated pytest suite across Modules 1–8
├── .env.example                    # Environment variable template (no real secrets)
├── .gitignore
├── main.py                         # CLI entry point: Module 1
├── run_preprocessing.py            # CLI entry point: Module 2
├── run_feature_extraction.py       # CLI entry point: Module 3
├── run_anomaly_detection.py        # CLI entry point: Module 4
├── run_spatiotemporal_tracking.py  # CLI entry point: Module 5
├── run_forecast_analysis.py        # CLI entry point: Module 6
├── run_risk_assessment.py          # CLI entry point: Module 7
├── run_dashboard_backend.py        # Launch script: Module 8 FastAPI server
├── pytest.ini
├── requirements.txt
└── README.md
```

*(Runtime directories `data/raw/`, `data/processed/`, `logs/`, `frontend/node_modules/`, `frontend/dist/`, and `.env` are excluded from version control via `.gitignore`.)*

---

## Sample Datasets

A lightweight [`sample_data/`](sample_data/) directory (~320 KB) is included with representative slices from Modules 1, 4, 5, 6, and 7 so reviewers can inspect data formats, model comparisons, tracks, and alerts immediately after cloning. Full raw datasets and generated SQLite/HTML artifacts are **not** committed to keep the repository fast and clean.

---

## Installation Instructions

### Prerequisites
- **Python 3.10+**
- **Node.js 18+** and **npm**
- **Git**

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd weather_anomaly_project
```

### 2. Set Up Python Virtual Environment & Dependencies
```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure Environment Variables
```bash
# Windows (PowerShell)
Copy-Item .env.example .env
Copy-Item frontend\.env.example frontend\.env

# macOS / Linux
cp .env.example .env
cp frontend/.env.example frontend/.env
```

Edit `.env` before running in shared or production environments:
- Set a strong random `JWT_SECRET_KEY`.
- Set `DASHBOARD_ADMIN_USER` and `DASHBOARD_ADMIN_PASSWORD`.
- Optionally configure `DATABASE_URL` (PostgreSQL) — leave blank to use local SQLite (`data/processed/risk_assessment/weather_risk.db`).
- Optionally configure `SMTP_*` variables for email notifications (disabled by default: `SMTP_ENABLED=false`).
- Open-Meteo open access requires **no API key**.

---

## Running the Pipeline & Backend

Run the modules sequentially from the project root to populate `data/processed/` and the SQLite/PostgreSQL database:

```bash
# Module 1: Collect historical + 7-day forecast weather data
python main.py

# Module 2: Clean, validate, scale & encode weather data
python run_preprocessing.py

# Module 3: Extract 68 multi-domain weather features
python run_feature_extraction.py

# Module 4: Train/evaluate Isolation Forest, LOF & One-Class SVM
python run_anomaly_detection.py

# Module 5: Perform spatio-temporal clustering & tracking
python run_spatiotemporal_tracking.py

# Module 6: Analyze 7-day medium-range forecast anomalies & baselines
python run_forecast_analysis.py

# Module 7: Compute risk scores, persist to DB & generate advisory alerts
python run_risk_assessment.py

# Module 8: Launch unified FastAPI backend (http://127.0.0.1:8000)
python run_dashboard_backend.py
```

For optional CLI arguments and standalone Module 7 API launch instructions, see [`docs/PIPELINE.md`](docs/PIPELINE.md).

---

## Frontend Execution Instructions

Open a second terminal inside `frontend/`:

```bash
cd frontend
npm install
npm run dev
```

- **Dashboard URL:** `http://127.0.0.1:5173`
- **Backend API URL:** `http://127.0.0.1:8000` (configured via `VITE_API_BASE_URL` in `frontend/.env`; leave blank to use Vite's `/api` dev proxy).
- **Production Build:** `npm run build` (outputs to `frontend/dist/`)

---

## API Documentation

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs` when the backend is running.

| Category | Key Endpoints |
| :--- | :--- |
| **Health & Auth** | `GET /health`, `POST /auth/login`, `GET /auth/me`, `POST /auth/logout` |
| **Dashboard & Weather** | `GET /dashboard/summary`, `GET /weather/locations`, `GET /weather/latest`, `POST /pipeline/sync` |
| **Anomalies (M4)** | `GET /anomalies`, `GET /anomalies/summary` |
| **Tracking (M5)** | `GET /tracking`, `GET /tracking/{track_id}` |
| **Forecast (M6)** | `GET /forecast`, `GET /forecast/summary` |
| **Risk & Alerts (M7)** | `GET /risk/assessments`, `GET /risk/summary`, `GET /risk/location/{location}`, `GET /alerts`, `GET /alerts/active`, `GET /alerts/{alert_id}`, `POST /alerts/generate`, `PATCH /alerts/{alert_id}/status` |

Full query parameter details and request examples are documented in [`docs/API.md`](docs/API.md).

---

## Running Tests

```bash
pytest -v
```

The test suite verifies data ingestion, preprocessing, feature extraction, ML anomaly detection, spatio-temporal tracking, forecast analysis, risk engine/alerts, and the unified Module 8 FastAPI backend with JWT authentication.

---

## Screenshots

Add captured screenshots of the running dashboard to [`docs/screenshots/`](docs/screenshots/) and link them below:

| View | Preview |
| :--- | :--- |
| **Overview Dashboard** | `docs/screenshots/overview_dashboard.png` *(placeholder — add after capturing)* |
| **Interactive Weather Map** | `docs/screenshots/weather_map.png` *(placeholder — add after capturing)* |
| **Anomaly Detection** | `docs/screenshots/anomaly_detection.png` *(placeholder — add after capturing)* |
| **Spatio-Temporal Tracking** | `docs/screenshots/spatiotemporal_tracking.png` *(placeholder — add after capturing)* |
| **7-Day Forecast Analysis** | `docs/screenshots/forecast_analysis.png` *(placeholder — add after capturing)* |
| **Risk Assessment & Alerts** | `docs/screenshots/risk_alerts.png` *(placeholder — add after capturing)* |

---

## Future Enhancements

- Ingest dense **gridded reanalysis/NWP datasets** (e.g., full ERA5 / GFS grids) to enable true cyclone and storm-system velocity estimation.
- Add **deep spatio-temporal models** (ConvLSTM, Spatio-Temporal Graph Neural Networks, or Autoencoders) alongside classical unsupervised baselines.
- Integrate **multi-year seasonal climatology** (10–30 years) for robust seasonal anomaly baselines.
- Implement **automated scheduled ingestion** via Celery/APScheduler or GitHub Actions / cloud cron jobs.
- Add **real-time push notifications** (WebSockets, SMS, webhook integrations such as Slack/Telegram).
- Provide **Docker / docker-compose** orchestration for one-command deployment of backend, PostgreSQL, and frontend.

---

## Disclaimer

All risk scores and generated alerts produced by this system are **advisory analytical outputs for research and educational monitoring only**. They do not constitute official meteorological warnings or emergency directives.

---

## Author Information

- **Author Name:** `[Your Full Name]`
- **Institution / Organization:** `[Your College / University / Organization]`
- **Department / Program:** `[e.g., B.Tech Computer Science & Engineering / AI & Data Science]`
- **Email:** `[your.email@example.com]`
- **GitHub:** `[https://github.com/<your-username>]`
- **LinkedIn:** `[https://linkedin.com/in/<your-profile>]`
- **Project Supervisor / Guide:** `[Supervisor Name, if applicable]`
