# REST API Reference

The unified **Module 8 FastAPI Backend** (`src/dashboard_backend/app.py`) integrates Modules 1–8 and mounts the reusable **Module 7 Risk & Alert Router** (`src/risk_assessment/api.py`).

- **Base URL (Local Dev):** `http://127.0.0.1:8000`
- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Alternative ReDoc:** `http://127.0.0.1:8000/redoc`

All endpoints except `/health` and `/auth/login` require a valid JWT Bearer token:
```http
Authorization: Bearer <access_token>
```

---

## Public & Authentication Endpoints

| Method | Endpoint | Auth | Description |
| :--- | :--- | :---: | :--- |
| `GET` | `/health` | No | Service health and database connectivity status. |
| `POST` | `/auth/login` | No | Authenticate with `{ "username", "password" }` and receive a signed HS256 JWT token. |
| `GET` | `/auth/me` | Yes | Return profile details for the authenticated user. |
| `POST` | `/auth/logout` | Yes | Acknowledge logout for the current session. |

---

## Dashboard & Weather Endpoints (Module 8 / Modules 1–3)

| Method | Endpoint | Query Parameters | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/dashboard/summary` | — | KPI summary counts, risk category distribution, forecast horizon, and spatial coverage status. |
| `GET` | `/weather/locations` | — | List all monitored geographic locations. |
| `GET` | `/weather/latest` | `location`, `risk_level`, `event_type`, `start_date`, `end_date` | Latest highest-priority weather, anomaly, and risk snapshot per location (for the interactive map). |
| `POST` | `/pipeline/sync` | — | Synchronize processed CSV/JSON outputs from Modules 1–7 into the database. |

---

## Anomaly Detection Endpoints (Module 4)

| Method | Endpoint | Query Parameters | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/anomalies` | `search`, `location`, `severity`, `dataset_type`, `anomaly_only`, `sort_by`, `sort_dir`, `page`, `page_size` | Paginated, sortable list of weather records and anomaly predictions. |
| `GET` | `/anomalies/summary` | — | Total counts, anomaly rate, severity breakdown, per-location metrics, and model comparison stats. |

---

## Spatio-Temporal Tracking Endpoints (Module 5)

| Method | Endpoint | Query Parameters | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/tracking` | `dataset_type`, `location`, `cluster_id` | List anomaly tracks, spatial clusters, and spatial coverage/movement analysis status. |
| `GET` | `/tracking/{track_id}` | — | Detailed observation sequence, duration, trend, and severity progression for a single track. |

---

## Medium-Range Forecast Endpoints (Module 6)

| Method | Endpoint | Query Parameters | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/forecast` | `location`, `start_date`, `end_date`, `risk_classification` | Hourly medium-range forecast records with anomaly scores and risk classifications. |
| `GET` | `/forecast/summary` | — | Forecast metadata, per-location summaries, baseline sufficiency, and historical comparison metrics. |

---

## Risk Assessment & Alert Endpoints (Module 7 Router)

Mounted under the unified app (JWT-protected) and also available standalone via `src.risk_assessment.api:app`.

| Method | Endpoint | Parameters / Body | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/risk/assessments` | `location`, `risk_category`, `dataset_type`, `limit` | List scored weather risk assessments (Module 8 unified endpoint). |
| `GET` | `/risk/summary` | — | Aggregate risk statistics and active alert totals. |
| `GET` | `/risk/location/{location}` | Path: `location` | Risk profile and alerts for a specific city station. |
| `GET` | `/alerts` | `location`, `risk_category`, `status`, `start_date`, `end_date` | Filtered list of generated weather advisory alerts. |
| `GET` | `/alerts/active` | — | Currently active/updated alerts. |
| `GET` | `/alerts/location/{location}` | Path: `location` | Alert history for a specific location. |
| `GET` | `/alerts/{alert_id}` | Path: `alert_id` | Full alert details including status history. |
| `POST` | `/alerts/generate` | `{ "min_alert_score", "dataset_filter" }` | Re-run Module 7 risk pipeline and generate deduplicated alerts. |
| `PATCH` | `/alerts/{alert_id}/status` | `{ "status", "acknowledged", "changed_by", "reason" }` | Update alert lifecycle status and record audit metadata. |

---

## Example Login Request

```bash
curl -X POST http://127.0.0.1:8000/auth/login \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "<your-configured-password>"}'
```

Use the returned `access_token` in subsequent requests:
```bash
curl http://127.0.0.1:8000/dashboard/summary \
  -H "Authorization: Bearer <access_token>"
```
