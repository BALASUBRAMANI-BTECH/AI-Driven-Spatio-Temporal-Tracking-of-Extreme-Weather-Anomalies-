"""Unified FastAPI application integrating Modules 1-8 for the React dashboard."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Generator

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import asc, desc, func, select, text
from sqlalchemy.orm import Session

from config.settings import Settings, get_settings
from src.dashboard_backend.auth import (
    authenticate_user,
    create_access_token,
    ensure_default_admin_user,
    make_current_user_dependency,
)
from src.dashboard_backend.integration_service import SystemIntegrationService
from src.dashboard_backend.schemas import (
    AnomalyTrackOut,
    DashboardSummaryResponse,
    ForecastItemOut,
    HealthResponse,
    LocationItem,
    LoginRequest,
    PaginatedAnomaliesResponse,
    RiskAssessmentItemOut,
    TokenResponse,
    UserOut,
    WeatherObservationOut,
)
from src.risk_assessment.api import build_risk_alert_router
from src.risk_assessment.database import create_db_engine, get_session_factory, init_db
from src.risk_assessment.models import (
    AnomalyTrackRecord,
    ForecastResultRecord,
    LocationRecord,
    RiskAssessmentRecord,
    WeatherAlertRecord,
    WeatherObservationRecord,
)


def create_dashboard_app(
    database_url: str | None = None,
    settings: Settings | None = None,
    sync_on_startup: bool = True,
) -> FastAPI:
    """Create unified FastAPI app with JWT auth, CORS, and Modules 1-8 endpoints."""
    app_settings = settings or get_settings()
    engine = create_db_engine(database_url)
    init_db(engine)
    SessionLocal = get_session_factory(engine)
    integration = SystemIntegrationService(
        settings=app_settings, database_url=database_url
    )

    with SessionLocal() as session:
        ensure_default_admin_user(session)
        if sync_on_startup:
            # Ensure weather_observations, anomaly_tracks & forecast_results are populated
            if session.query(WeatherObservationRecord).count() == 0:
                integration.sync_outputs_to_db(session)

    app = FastAPI(
        title="AI Weather Anomaly Spatio-Temporal Tracking API",
        version="1.0.0",
        description="Unified Module 1-8 backend serving the interactive React dashboard.",
    )

    cors_raw = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173",
    )
    allow_origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_db() -> Generator[Session, None, None]:
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    get_current_user = make_current_user_dependency(get_db)

    # --- Public Health & Auth Endpoints ---

    @app.get("/health", response_model=HealthResponse)
    def health(db: Session = Depends(get_db)) -> HealthResponse:
        db_ok = True
        try:
            db.execute(text("SELECT 1"))
        except Exception:
            db_ok = False
        return HealthResponse(
            status="healthy" if db_ok else "degraded",
            database_connected=db_ok,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )

    @app.post("/auth/login", response_model=TokenResponse)
    def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
        user = authenticate_user(db, payload.username, payload.password)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect username or password.",
            )
        token = create_access_token(user.username, user.role)
        return TokenResponse(access_token=token, user=UserOut.model_validate(user))

    @app.get("/auth/me", response_model=UserOut)
    def auth_me(current_user=Depends(get_current_user)) -> UserOut:
        return UserOut.model_validate(current_user)

    @app.post("/auth/logout")
    def auth_logout(current_user=Depends(get_current_user)) -> dict[str, str]:
        return {"status": "logged_out", "username": current_user.username}

    # --- Protected Dashboard & Module 1-7 Endpoints ---

    @app.get("/dashboard/summary", response_model=DashboardSummaryResponse)
    def dashboard_summary(
        db: Session = Depends(get_db),
        _user=Depends(get_current_user),
    ) -> DashboardSummaryResponse:
        total_locs = int(db.query(LocationRecord).count())
        total_records = int(db.query(WeatherObservationRecord).count())
        total_anomalies = int(
            db.query(WeatherObservationRecord)
            .filter(WeatherObservationRecord.anomaly_prediction == 1)
            .count()
        )
        active_alerts = int(
            db.query(WeatherAlertRecord)
            .filter(WeatherAlertRecord.status.in_(["Active", "Updated"]))
            .count()
        )
        high_risk = int(
            db.query(RiskAssessmentRecord)
            .filter(RiskAssessmentRecord.risk_category == "High")
            .count()
        )
        extreme_risk = int(
            db.query(RiskAssessmentRecord)
            .filter(RiskAssessmentRecord.risk_category == "Extreme")
            .count()
        )

        risk_rows = (
            db.query(
                RiskAssessmentRecord.risk_category,
                func.count(RiskAssessmentRecord.id),
            )
            .group_by(RiskAssessmentRecord.risk_category)
            .all()
        )
        risk_dist = {str(cat): int(cnt) for cat, cnt in risk_rows}

        latest_ts = db.query(func.max(WeatherObservationRecord.timestamp)).scalar()
        fc_min, fc_max = db.query(
            func.min(ForecastResultRecord.timestamp),
            func.max(ForecastResultRecord.timestamp),
        ).one()
        horizon_days = (
            round(((fc_max - fc_min).total_seconds() / 3600.0 + 1.0) / 24.0, 2)
            if fc_min and fc_max
            else 0.0
        )

        cov_status = "sparse_isolated_city_stations"
        trk_summary_path = (
            app_settings.data_processed_dir
            / "spatiotemporal"
            / "tracking_summary.json"
        )
        if trk_summary_path.is_file():
            try:
                cov_status = json.loads(
                    trk_summary_path.read_text(encoding="utf-8")
                ).get("spatial_coverage", {}).get("coverage_status", cov_status)
            except Exception:
                pass

        return DashboardSummaryResponse(
            total_monitored_locations=total_locs,
            total_weather_records=total_records,
            total_detected_anomalies=total_anomalies,
            active_weather_alerts=active_alerts,
            high_risk_events=high_risk,
            extreme_risk_events=extreme_risk,
            risk_category_distribution=risk_dist,
            latest_observation_timestamp=latest_ts.isoformat() if latest_ts else None,
            forecast_horizon_days=horizon_days,
            spatial_coverage_status=cov_status,
        )

    @app.get("/weather/locations", response_model=list[LocationItem])
    def weather_locations(
        db: Session = Depends(get_db),
        _user=Depends(get_current_user),
    ) -> list[LocationItem]:
        rows = db.execute(
            select(LocationRecord).order_by(LocationRecord.location_name)
        ).scalars().all()
        return [LocationItem.model_validate(r) for r in rows]

    @app.get("/weather/latest", response_model=list[dict[str, Any]])
    def weather_latest(
        location: str | None = Query(default=None),
        risk_level: str | None = Query(default=None),
        event_type: str | None = Query(default=None),
        start_date: datetime | None = Query(default=None),
        end_date: datetime | None = Query(default=None),
        db: Session = Depends(get_db),
        _user=Depends(get_current_user),
    ) -> list[dict[str, Any]]:
        """Return latest weather + anomaly + risk record per monitored location for the map."""
        locs = db.execute(select(LocationRecord)).scalars().all()
        out: list[dict[str, Any]] = []
        for loc in locs:
            if location and loc.location_name.lower() != location.strip().lower():
                continue

            obs_stmt = select(WeatherObservationRecord).where(
                WeatherObservationRecord.location_name == loc.location_name
            )
            if start_date:
                obs_stmt = obs_stmt.where(WeatherObservationRecord.timestamp >= start_date)
            if end_date:
                obs_stmt = obs_stmt.where(WeatherObservationRecord.timestamp <= end_date)
            obs_stmt = obs_stmt.order_by(
                WeatherObservationRecord.anomaly_score.desc(),
                WeatherObservationRecord.timestamp.desc(),
            ).limit(1)
            obs = db.execute(obs_stmt).scalar_one_or_none()
            if obs is None:
                continue

            risk_stmt = (
                select(RiskAssessmentRecord)
                .where(RiskAssessmentRecord.location_name == loc.location_name)
                .order_by(RiskAssessmentRecord.risk_score.desc())
                .limit(1)
            )
            risk = db.execute(risk_stmt).scalar_one_or_none()
            risk_cat = risk.risk_category if risk else "Normal"
            risk_score = risk.risk_score if risk else 0.0
            dom_event = risk.dominant_event_type if risk else "Normal_Conditions"

            if risk_level and risk_cat.lower() != risk_level.strip().lower():
                continue
            if event_type and event_type.lower() not in dom_event.lower() and event_type.lower() not in obs.anomaly_drivers.lower():
                continue

            out.append(
                {
                    "location_name": loc.location_name,
                    "state": loc.state,
                    "latitude": loc.latitude,
                    "longitude": loc.longitude,
                    "timestamp": obs.timestamp.isoformat(),
                    "dataset_type": obs.dataset_type,
                    "temperature_2m": obs.temperature_2m,
                    "relative_humidity_2m": obs.relative_humidity_2m,
                    "precipitation": obs.precipitation,
                    "wind_speed_10m": obs.wind_speed_10m,
                    "surface_pressure": obs.surface_pressure,
                    "cloud_cover": obs.cloud_cover,
                    "anomaly_prediction": obs.anomaly_prediction,
                    "anomaly_score": obs.anomaly_score,
                    "severity_level": obs.severity_level,
                    "anomaly_drivers": obs.anomaly_drivers,
                    "risk_category": risk_cat,
                    "risk_score": risk_score,
                    "dominant_event_type": dom_event,
                    "track_id": risk.track_id if risk else "NONE",
                }
            )
        return out

    @app.get("/anomalies", response_model=PaginatedAnomaliesResponse)
    def list_anomalies(
        search: str | None = Query(default=None),
        location: str | None = Query(default=None),
        severity: str | None = Query(default=None),
        dataset_type: str | None = Query(default=None),
        anomaly_only: bool = Query(default=False),
        sort_by: str = Query(default="anomaly_score"),
        sort_dir: str = Query(default="desc"),
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=25, ge=1, le=200),
        db: Session = Depends(get_db),
        _user=Depends(get_current_user),
    ) -> PaginatedAnomaliesResponse:
        stmt = select(WeatherObservationRecord)
        if anomaly_only:
            stmt = stmt.where(WeatherObservationRecord.anomaly_prediction == 1)
        if location:
            stmt = stmt.where(
                func.lower(WeatherObservationRecord.location_name)
                == location.strip().lower()
            )
        if severity:
            stmt = stmt.where(
                func.lower(WeatherObservationRecord.severity_level)
                == severity.strip().lower()
            )
        if dataset_type:
            stmt = stmt.where(
                func.lower(WeatherObservationRecord.dataset_type)
                == dataset_type.strip().lower()
            )
        if search:
            q = f"%{search.strip().lower()}%"
            stmt = stmt.where(
                func.lower(WeatherObservationRecord.location_name).like(q)
                | func.lower(WeatherObservationRecord.anomaly_drivers).like(q)
                | func.lower(WeatherObservationRecord.severity_level).like(q)
            )

        total = int(
            db.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
        )
        sort_col = getattr(
            WeatherObservationRecord, sort_by, WeatherObservationRecord.anomaly_score
        )
        order_expr = desc(sort_col) if sort_dir.lower() == "desc" else asc(sort_col)
        rows = (
            db.execute(
                stmt.order_by(order_expr)
                .offset((page - 1) * page_size)
                .limit(page_size)
            )
            .scalars()
            .all()
        )
        return PaginatedAnomaliesResponse(
            total=total,
            page=page,
            page_size=page_size,
            items=[WeatherObservationOut.model_validate(r) for r in rows],
        )

    @app.get("/anomalies/summary")
    def anomalies_summary(
        db: Session = Depends(get_db),
        _user=Depends(get_current_user),
    ) -> dict[str, Any]:
        total = int(db.query(WeatherObservationRecord).count())
        detected = int(
            db.query(WeatherObservationRecord)
            .filter(WeatherObservationRecord.anomaly_prediction == 1)
            .count()
        )
        sev_rows = (
            db.query(
                WeatherObservationRecord.severity_level,
                func.count(WeatherObservationRecord.id),
            )
            .group_by(WeatherObservationRecord.severity_level)
            .all()
        )
        loc_rows = (
            db.query(
                WeatherObservationRecord.location_name,
                func.count(WeatherObservationRecord.id),
                func.sum(WeatherObservationRecord.anomaly_prediction),
                func.max(WeatherObservationRecord.anomaly_score),
            )
            .group_by(WeatherObservationRecord.location_name)
            .all()
        )
        comp_path = app_settings.data_processed_dir / "anomaly_model_comparison.csv"
        model_comp = []
        if comp_path.is_file():
            import pandas as pd

            model_comp = pd.read_csv(comp_path).fillna(0).to_dict(orient="records")

        return {
            "total_records": total,
            "detected_anomalies": detected,
            "anomaly_rate_pct": round(100.0 * detected / max(1, total), 2),
            "severity_distribution": {str(k): int(v) for k, v in sev_rows},
            "by_location": [
                {
                    "location_name": str(loc),
                    "total_records": int(tot),
                    "anomalies": int(anom or 0),
                    "max_score": round(float(mx or 0.0), 4),
                }
                for loc, tot, anom, mx in loc_rows
            ],
            "model_comparison": model_comp,
        }

    @app.get("/tracking")
    def list_tracking(
        dataset_type: str | None = Query(default=None),
        location: str | None = Query(default=None),
        cluster_id: str | None = Query(default=None),
        db: Session = Depends(get_db),
        _user=Depends(get_current_user),
    ) -> dict[str, Any]:
        stmt = select(AnomalyTrackRecord)
        if dataset_type:
            stmt = stmt.where(AnomalyTrackRecord.dataset_type == dataset_type)
        if location:
            stmt = stmt.where(
                func.lower(AnomalyTrackRecord.location_name) == location.strip().lower()
            )
        if cluster_id:
            stmt = stmt.where(AnomalyTrackRecord.cluster_id == cluster_id)
        rows = (
            db.execute(stmt.order_by(AnomalyTrackRecord.timestamp.asc()))
            .scalars()
            .all()
        )

        clusters = []
        clusters_csv = (
            app_settings.data_processed_dir
            / "spatiotemporal"
            / "anomaly_clusters.csv"
        )
        if clusters_csv.is_file():
            import pandas as pd

            clusters = pd.read_csv(clusters_csv).fillna("").to_dict(orient="records")

        movement_info: dict[str, Any] = {
            "status": "insufficient_spatial_coverage",
            "spatial_coverage_sufficient": False,
        }
        summary_json = (
            app_settings.data_processed_dir
            / "spatiotemporal"
            / "tracking_summary.json"
        )
        if summary_json.is_file():
            try:
                movement_info = json.loads(
                    summary_json.read_text(encoding="utf-8")
                ).get("movement_analysis", movement_info)
            except Exception:
                pass

        return {
            "count": len(rows),
            "unique_tracks": len({r.track_id for r in rows}),
            "clusters": clusters,
            "movement_analysis": movement_info,
            "items": [AnomalyTrackOut.model_validate(r).model_dump() for r in rows],
        }

    @app.get("/tracking/{track_id}")
    def get_track_detail(
        track_id: str,
        db: Session = Depends(get_db),
        _user=Depends(get_current_user),
    ) -> dict[str, Any]:
        rows = (
            db.execute(
                select(AnomalyTrackRecord)
                .where(AnomalyTrackRecord.track_id == track_id)
                .order_by(AnomalyTrackRecord.timestamp.asc())
            )
            .scalars()
            .all()
        )
        if not rows:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Track '{track_id}' not found.",
            )
        return {
            "track_id": track_id,
            "steps": len(rows),
            "locations": sorted({r.location_name for r in rows}),
            "start_time": rows[0].timestamp.isoformat(),
            "last_observed_time": rows[-1].timestamp.isoformat(),
            "duration_hours": rows[0].track_duration_hours,
            "score_trend": rows[0].score_trend,
            "severity_progression": rows[0].severity_progression,
            "movement_status": rows[0].movement_status,
            "observations": [AnomalyTrackOut.model_validate(r).model_dump() for r in rows],
        }

    @app.get("/forecast", response_model=list[ForecastItemOut])
    def list_forecast(
        location: str | None = Query(default=None),
        start_date: datetime | None = Query(default=None),
        end_date: datetime | None = Query(default=None),
        risk_classification: str | None = Query(default=None),
        db: Session = Depends(get_db),
        _user=Depends(get_current_user),
    ) -> list[ForecastItemOut]:
        stmt = select(ForecastResultRecord)
        if location:
            stmt = stmt.where(
                func.lower(ForecastResultRecord.location_name)
                == location.strip().lower()
            )
        if start_date:
            stmt = stmt.where(ForecastResultRecord.timestamp >= start_date)
        if end_date:
            stmt = stmt.where(ForecastResultRecord.timestamp <= end_date)
        if risk_classification:
            stmt = stmt.where(
                ForecastResultRecord.risk_classification == risk_classification
            )
        rows = (
            db.execute(stmt.order_by(ForecastResultRecord.timestamp.asc()))
            .scalars()
            .all()
        )
        return [ForecastItemOut.model_validate(r) for r in rows]

    @app.get("/forecast/summary")
    def forecast_summary(
        _user=Depends(get_current_user),
    ) -> dict[str, Any]:
        import pandas as pd

        fc_dir = app_settings.data_processed_dir / "forecast_analysis"
        summary_rows = []
        hist_comp = []
        report_meta = {}
        if (fc_dir / "forecast_summary.csv").is_file():
            summary_rows = (
                pd.read_csv(fc_dir / "forecast_summary.csv")
                .fillna("")
                .to_dict(orient="records")
            )
        if (fc_dir / "historical_comparison.csv").is_file():
            hist_comp = (
                pd.read_csv(fc_dir / "historical_comparison.csv")
                .fillna(0)
                .to_dict(orient="records")
            )
        if (fc_dir / "forecast_risk_report.json").is_file():
            report_meta = json.loads(
                (fc_dir / "forecast_risk_report.json").read_text(encoding="utf-8")
            )
        return {
            "forecast_metadata": report_meta.get("forecast_metadata", {}),
            "historical_comparison_sufficiency": report_meta.get(
                "historical_comparison_sufficiency", {}
            ),
            "location_summary": summary_rows,
            "historical_comparison": hist_comp,
        }

    @app.get("/risk/assessments", response_model=list[RiskAssessmentItemOut])
    def list_risk_assessments(
        location: str | None = Query(default=None),
        risk_category: str | None = Query(default=None),
        dataset_type: str | None = Query(default=None),
        limit: int = Query(default=200, ge=1, le=1000),
        db: Session = Depends(get_db),
        _user=Depends(get_current_user),
    ) -> list[RiskAssessmentItemOut]:
        stmt = select(RiskAssessmentRecord)
        if location:
            stmt = stmt.where(
                func.lower(RiskAssessmentRecord.location_name)
                == location.strip().lower()
            )
        if risk_category:
            stmt = stmt.where(
                func.lower(RiskAssessmentRecord.risk_category)
                == risk_category.strip().lower()
            )
        if dataset_type:
            stmt = stmt.where(RiskAssessmentRecord.dataset_type == dataset_type)
        rows = (
            db.execute(
                stmt.order_by(
                    RiskAssessmentRecord.risk_score.desc(),
                    RiskAssessmentRecord.timestamp.asc(),
                ).limit(limit)
            )
            .scalars()
            .all()
        )
        return [RiskAssessmentItemOut.model_validate(r) for r in rows]

    @app.post("/pipeline/sync")
    def sync_pipeline(
        db: Session = Depends(get_db),
        _user=Depends(get_current_user),
    ) -> dict[str, Any]:
        counts = integration.sync_outputs_to_db(db)
        return {"status": "synchronized", "counts": counts}

    # Reuse Module 7 endpoints (protected by JWT in unified dashboard app)
    app.include_router(
        build_risk_alert_router(
            get_db=get_db,
            app_settings=app_settings,
            database_url=database_url,
            dependencies=[Depends(get_current_user)],
        )
    )

    return app


app = create_dashboard_app()
