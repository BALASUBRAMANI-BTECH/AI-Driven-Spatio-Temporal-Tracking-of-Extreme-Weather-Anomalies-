import React, { useState } from "react";
import { trackingApi, weatherApi } from "../services/weatherApi";
import { useApiData } from "../hooks/useApiData";
import LeafletWeatherMap from "../components/LeafletWeatherMap";
import RiskBadge from "../components/RiskBadge";
import { EmptyState, ErrorBanner, LoadingSpinner } from "../components/LoadingState";

export default function WeatherMapPage() {
  const [locationFilter, setLocationFilter] = useState("");
  const [riskFilter, setRiskFilter] = useState("");
  const [eventFilter, setEventFilter] = useState("");
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [selectedPoint, setSelectedPoint] = useState(null);

  const { data: locations } = useApiData(() => weatherApi.getLocations(), []);
  const { data: trackingData } = useApiData(() => trackingApi.list(), []);

  const { data: points, loading, error, reload } = useApiData(
    () =>
      weatherApi.getLatest({
        location: locationFilter || undefined,
        risk_level: riskFilter || undefined,
        event_type: eventFilter || undefined,
        start_date: startDate ? `${startDate}T00:00:00Z` : undefined,
        end_date: endDate ? `${endDate}T23:59:59Z` : undefined,
      }),
    [locationFilter, riskFilter, eventFilter, startDate, endDate]
  );

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-xl font-bold text-slate-100">
          Weather Monitoring Map
        </h2>
        <p className="text-xs text-slate-400">
          Interactive Leaflet geospatial view with DBSCAN cluster overlays. Click any
          marker to inspect live station parameters.
        </p>
      </div>

      {/* Map Filters */}
      <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
        <select
          value={locationFilter}
          onChange={(e) => setLocationFilter(e.target.value)}
          className="px-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200"
        >
          <option value="">All Locations</option>
          {(locations || []).map((loc) => (
            <option key={loc.location_name} value={loc.location_name}>
              {loc.location_name}
            </option>
          ))}
        </select>

        <select
          value={riskFilter}
          onChange={(e) => setRiskFilter(e.target.value)}
          className="px-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200"
        >
          <option value="">All Risk Levels</option>
          {["Normal", "Low", "Moderate", "High", "Extreme"].map((lvl) => (
            <option key={lvl} value={lvl}>
              {lvl}
            </option>
          ))}
        </select>

        <input
          type="text"
          placeholder="Filter weather event type..."
          value={eventFilter}
          onChange={(e) => setEventFilter(e.target.value)}
          className="px-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200"
        />

        <input
          type="date"
          value={startDate}
          onChange={(e) => setStartDate(e.target.value)}
          className="px-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200"
        />
        <input
          type="date"
          value={endDate}
          onChange={(e) => setEndDate(e.target.value)}
          className="px-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200"
        />
      </div>

      {loading && <LoadingSpinner message="Loading station telemetry..." />}
      {error && <ErrorBanner message={error} onRetry={reload} />}

      {!loading && !error && (!points || points.length === 0) && (
        <EmptyState title="No stations match these filters" />
      )}

      {!loading && !error && points && points.length > 0 && (
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
          <div className="xl:col-span-2">
            <LeafletWeatherMap
              points={points}
              clusters={trackingData?.clusters || []}
              onSelectPoint={setSelectedPoint}
              height={500}
            />
          </div>

          <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-5 space-y-4">
            <h3 className="text-sm font-semibold text-slate-200">
              Selected Station Details
            </h3>
            {!selectedPoint ? (
              <p className="text-xs text-slate-400">
                Click a station marker on the map to inspect its coordinates,
                meteorological measurements, anomaly score, risk category, and
                detection timestamp.
              </p>
            ) : (
              <div className="space-y-3 text-xs">
                <div className="flex items-center justify-between">
                  <span className="text-base font-bold text-slate-100">
                    {selectedPoint.location_name}
                  </span>
                  <RiskBadge label={selectedPoint.risk_category} />
                </div>
                <div className="grid grid-cols-2 gap-2.5 bg-[#060b16] p-3 rounded-lg border border-slate-800">
                  <div>
                    <p className="text-slate-400">Coordinates</p>
                    <p className="font-mono text-slate-200">
                      {selectedPoint.latitude.toFixed(4)},{" "}
                      {selectedPoint.longitude.toFixed(4)}
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-400">Anomaly Score</p>
                    <p className="font-semibold text-sky-300">
                      {Number(selectedPoint.anomaly_score).toFixed(4)}
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-400">Temperature</p>
                    <p className="text-slate-200">
                      {Number(selectedPoint.temperature_2m).toFixed(1)} °C
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-400">Precipitation</p>
                    <p className="text-slate-200">
                      {Number(selectedPoint.precipitation).toFixed(1)} mm
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-400">Wind Speed</p>
                    <p className="text-slate-200">
                      {Number(selectedPoint.wind_speed_10m).toFixed(1)} km/h
                    </p>
                  </div>
                  <div>
                    <p className="text-slate-400">Surface Pressure</p>
                    <p className="text-slate-200">
                      {Number(selectedPoint.surface_pressure).toFixed(1)} hPa
                    </p>
                  </div>
                </div>
                <div>
                  <p className="text-slate-400">Event / Drivers</p>
                  <p className="text-slate-200 mt-0.5">
                    {selectedPoint.dominant_event_type} ({selectedPoint.anomaly_drivers})
                  </p>
                </div>
                <div>
                  <p className="text-slate-400">Detection Timestamp (UTC)</p>
                  <p className="font-mono text-slate-300 mt-0.5">
                    {selectedPoint.timestamp}
                  </p>
                </div>
                <div>
                  <p className="text-slate-400">Module 5 Track ID</p>
                  <p className="font-mono text-sky-300 mt-0.5">
                    {selectedPoint.track_id}
                  </p>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
