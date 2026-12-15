"""FastAPI backend for Module 7: Weather Risk Assessment and Alert Management."""

from __future__ import annotations

from datetime import datetime
from typing import Callable, Generator, Sequence

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, status
from sqlalchemy.orm import Session

from config.settings import Settings, get_settings
from src.risk_assessment.alert_manager import AlertManager
from src.risk_assessment.database import create_db_engine, get_session_factory, init_db
from src.risk_assessment.exceptions import AlertManagementError, RiskInputValidationError
from src.risk_assessment.risk_pipeline import WeatherRiskPipeline
from src.risk_assessment.schemas import (
    AlertDetailResponse,
    AlertGenerateRequest,
    AlertGenerateResponse,
    AlertListResponse,
    AlertStatusUpdateRequest,
    LocationRiskResponse,
    RiskSummaryResponse,
)


def build_risk_alert_router(
    get_db: Callable[[], Generator[Session, None, None]],
    app_settings: Settings,
    database_url: str | None = None,
    dependencies: Sequence[object] | None = None,
) -> APIRouter:
    """Build reusable Module 7 risk & alert router shared by Module 7 & Module 8."""
    manager = AlertManager()
    router = APIRouter(dependencies=list(dependencies) if dependencies else None)

    @router.get("/alerts", response_model=AlertListResponse)
    def list_alerts(
        location: str | None = Query(default=None),
        risk_category: str | None = Query(default=None),
        alert_status: str | None = Query(default=None, alias="status"),
        start_date: datetime | None = Query(default=None),
        end_date: datetime | None = Query(default=None),
        db: Session = Depends(get_db),
    ) -> AlertListResponse:
        rows = manager.list_alerts(
            session=db,
            location=location,
            risk_category=risk_category,
            status=alert_status,
            start_date=start_date,
            end_date=end_date,
        )
        return AlertListResponse(count=len(rows), alerts=rows)

    @router.get("/alerts/active", response_model=AlertListResponse)
    def list_active_alerts(db: Session = Depends(get_db)) -> AlertListResponse:
        rows = manager.list_active_alerts(session=db)
        return AlertListResponse(count=len(rows), alerts=rows)

    @router.get("/alerts/location/{location}", response_model=AlertListResponse)
    def list_alerts_by_location(
        location: str, db: Session = Depends(get_db)
    ) -> AlertListResponse:
        rows = manager.list_alerts(session=db, location=location)
        return AlertListResponse(count=len(rows), alerts=rows)

    @router.get("/alerts/{alert_id}", response_model=AlertDetailResponse)
    def get_alert(alert_id: str, db: Session = Depends(get_db)) -> AlertDetailResponse:
        try:
            return manager.get_alert_by_id(session=db, alert_id=alert_id)
        except AlertManagementError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc

    @router.get("/risk/summary", response_model=RiskSummaryResponse)
    def get_risk_summary(db: Session = Depends(get_db)) -> RiskSummaryResponse:
        summary = manager.get_risk_summary(session=db)
        return RiskSummaryResponse(**summary)

    @router.get("/risk/location/{location}", response_model=LocationRiskResponse)
    def get_location_risk(
        location: str, db: Session = Depends(get_db)
    ) -> LocationRiskResponse:
        try:
            loc_data = manager.get_location_risk(session=db, location=location)
            return LocationRiskResponse(**loc_data)
        except AlertManagementError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc

    @router.post(
        "/alerts/generate",
        response_model=AlertGenerateResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def generate_alerts(
        payload: AlertGenerateRequest | None = None,
        db: Session = Depends(get_db),
    ) -> AlertGenerateResponse:
        req = payload or AlertGenerateRequest()
        try:
            pipeline = WeatherRiskPipeline(
                settings=app_settings,
                database_url=database_url,
                min_alert_score=req.min_alert_score,
            )
            res = pipeline.run(dataset_filter=req.dataset_filter)
        except RiskInputValidationError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)
            ) from exc

        active_count = len(manager.list_active_alerts(session=db))
        stats = res["alert_stats"]
        return AlertGenerateResponse(
            status="completed",
            records_evaluated=res["database_summary"]["total_assessed_records"],
            alerts_created=stats["created"],
            alerts_updated=stats["updated"],
            duplicates_prevented=stats["duplicates_prevented"],
            active_alerts_total=active_count,
        )

    @router.patch("/alerts/{alert_id}/status", response_model=AlertDetailResponse)
    def update_alert_status(
        alert_id: str,
        payload: AlertStatusUpdateRequest,
        db: Session = Depends(get_db),
    ) -> AlertDetailResponse:
        try:
            return manager.update_status(
                session=db,
                alert_id=alert_id,
                new_status=payload.status,
                acknowledged=payload.acknowledged,
                changed_by=payload.changed_by,
                reason=payload.reason,
            )
        except AlertManagementError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)
            ) from exc

    return router


def create_app(
    database_url: str | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create and configure the standalone Module 7 FastAPI application."""
    app_settings = settings or get_settings()
    engine = create_db_engine(database_url)
    init_db(engine)
    SessionLocal = get_session_factory(engine)

    app = FastAPI(
        title="Weather Anomaly Risk Assessment & Alert API",
        version="1.0.0",
        description=(
            "Module 7 REST API serving weather risk assessments (0-100 advisory "
            "scoring bands) and deduplicated alerts."
        ),
    )
    app.state.database_url = database_url
    app.state.settings = app_settings

    def get_db() -> Generator[Session, None, None]:
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.include_router(
        build_risk_alert_router(
            get_db=get_db,
            app_settings=app_settings,
            database_url=database_url,
        )
    )
    return app


app = create_app()
