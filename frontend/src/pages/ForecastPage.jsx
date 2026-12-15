import React, { useState } from "react";
import { forecastApi, weatherApi } from "../services/weatherApi";
import { useApiData } from "../hooks/useApiData";
import PlotlyChart from "../components/PlotlyChart";
import RiskBadge from "../components/RiskBadge";
import { EmptyState, ErrorBanner, LoadingSpinner } from "../components/LoadingState";

export default function ForecastPage() {
  const [selectedLoc, setSelectedLoc] = useState("Bengaluru");
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");

  const { data: locations } = useApiData(() => weatherApi.getLocations(), []);
  const { data: summary } = useApiData(() => forecastApi.summary(), []);
  const { data: rows, loading, error, reload } = useApiData(
    () =>
      forecastApi.list({
        location: selectedLoc || undefined,
        start_date: startDate ? `${startDate}T00:00:00Z` : undefined,
        end_date: endDate ? `${endDate}T23:59:59Z` : undefined,
      }),
    [selectedLoc, startDate, endDate]
  );

  const meta = summary?.forecast_metadata || {};
  const suff = summary?.historical_comparison_sufficiency || {};
  const histComp = summary?.historical_comparison || [];

  const tsList = (rows || []).map((r) => r.timestamp);

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-100">
            Medium-Range Weather Forecast Analysis (Module 6)
          </h2>
          <p className="text-xs text-slate-400">
            Supported horizon: {meta.forecast_horizon_days ?? 7} days (
            {meta.forecast_start_utc?.slice(0, 10) || ""} →{" "}
            {meta.forecast_end_utc?.slice(0, 10) || ""}) | Model predictions (not
            observed).
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <select
            value={selectedLoc}
            onChange={(e) => setSelectedLoc(e.target.value)}
            className="px-3 py-2 rounded-lg bg-[#0f172a] border border-slate-700 text-xs text-slate-200"
          >
            <option value="">All Locations</option>
            {(locations || []).map((l) => (
              <option key={l.location_name} value={l.location_name}>
                {l.location_name}
              </option>
            ))}
          </select>
          <input
            type="date"
            value={startDate}
            onChange={(e) => setStartDate(e.target.value)}
            className="px-3 py-2 rounded-lg bg-[#0f172a] border border-slate-700 text-xs text-slate-200"
          />
          <input
            type="date"
            value={endDate}
            onChange={(e) => setEndDate(e.target.value)}
            className="px-3 py-2 rounded-lg bg-[#0f172a] border border-slate-700 text-xs text-slate-200"
          />
        </div>
      </div>

      {suff.limitation_note && (
        <div className="rounded-xl bg-sky-950/30 border border-sky-500/30 px-4 py-2.5 text-xs text-sky-200">
          Historical Comparison Status: <strong>{suff.status}</strong> —{" "}
          {suff.limitation_note}
        </div>
      )}

      {loading && <LoadingSpinner message="Loading 7-day forecast..." />}
      {error && <ErrorBanner message={error} onRetry={reload} />}
      {!loading && !error && (!rows || rows.length === 0) && (
        <EmptyState title="No forecast observations match filter" />
      )}

      {!loading && !error && rows && rows.length > 0 && (
        <>
          <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
            <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
              <h3 className="text-sm font-semibold text-slate-200 mb-2">
                Temperature & Forecast Anomaly Predictions
              </h3>
              <PlotlyChart
                height={310}
                data={[
                  {
                    type: "scatter",
                    mode: "lines",
                    name: "2m Temp (°C)",
                    x: tsList,
                    y: rows.map((r) => r.temperature_2m),
                    line: { color: "#38bdf8" },
                  },
                  {
                    type: "scatter",
                    mode: "markers",
                    name: "ML Anomaly",
                    x: rows
                      .filter((r) => r.anomaly_prediction === 1)
                      .map((r) => r.timestamp),
                    y: rows
                      .filter((r) => r.anomaly_prediction === 1)
                      .map((r) => r.temperature_2m),
                    marker: { color: "#ef4444", size: 8 },
                  },
                ]}
                layout={{ yaxis: { title: "°C" } }}
              />
            </div>

            <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
              <h3 className="text-sm font-semibold text-slate-200 mb-2">
                Rainfall & Wind Speed Forecast
              </h3>
              <PlotlyChart
                height={310}
                data={[
                  {
                    type: "bar",
                    name: "Precipitation (mm/h)",
                    x: tsList,
                    y: rows.map((r) => r.precipitation),
                    marker: { color: "#0ea5e9" },
                  },
                  {
                    type: "scatter",
                    mode: "lines",
                    name: "Wind Speed (km/h)",
                    x: tsList,
                    y: rows.map((r) => r.wind_speed_10m),
                    yaxis: "y2",
                    line: { color: "#f59e0b" },
                  },
                ]}
                layout={{
                  yaxis: { title: "Rain (mm)" },
                  yaxis2: {
                    title: "Wind (km/h)",
                    overlaying: "y",
                    side: "right",
                    gridcolor: "transparent",
                  },
                }}
              />
            </div>

            <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
              <h3 className="text-sm font-semibold text-slate-200 mb-2">
                Relative Humidity (%) & Surface Pressure (hPa)
              </h3>
              <PlotlyChart
                height={310}
                data={[
                  {
                    type: "scatter",
                    mode: "lines",
                    name: "Humidity (%)",
                    x: tsList,
                    y: rows.map((r) => r.relative_humidity_2m),
                    line: { color: "#2dd4bf" },
                  },
                  {
                    type: "scatter",
                    mode: "lines",
                    name: "Pressure (hPa)",
                    x: tsList,
                    y: rows.map((r) => r.surface_pressure),
                    yaxis: "y2",
                    line: { color: "#a78bfa" },
                  },
                ]}
                layout={{
                  yaxis: { title: "Humidity (%)" },
                  yaxis2: {
                    title: "Pressure (hPa)",
                    overlaying: "y",
                    side: "right",
                    gridcolor: "transparent",
                  },
                }}
              />
            </div>

            <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
              <h3 className="text-sm font-semibold text-slate-200 mb-2">
                Historical vs Forecast Mean Temperature (°C)
              </h3>
              <PlotlyChart
                height={310}
                data={[
                  {
                    type: "bar",
                    name: "Historical Mean",
                    x: histComp.map((h) => h.location_name),
                    y: histComp.map((h) => h.historical_temp_mean_c),
                    marker: { color: "#64748b" },
                  },
                  {
                    type: "bar",
                    name: "Forecast Mean",
                    x: histComp.map((h) => h.location_name),
                    y: histComp.map((h) => h.forecast_temp_mean_c),
                    marker: { color: "#38bdf8" },
                  },
                ]}
                layout={{ barmode: "group", yaxis: { title: "°C" } }}
              />
            </div>
          </div>

          <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4 overflow-x-auto">
            <h3 className="text-sm font-semibold text-slate-200 mb-3">
              Historical Comparison Table
            </h3>
            <table className="w-full text-left text-xs">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-3">Location</th>
                  <th className="py-2 pr-3">Hist Temp Mean</th>
                  <th className="py-2 pr-3">Fcst Temp Mean</th>
                  <th className="py-2 pr-3">Temp Anomaly</th>
                  <th className="py-2 pr-3">Fcst Rain Total</th>
                  <th className="py-2 pr-3">Wind Dev</th>
                  <th className="py-2">Pressure Dev</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {histComp.map((h) => (
                  <tr key={h.location_name} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-3 font-medium">{h.location_name}</td>
                    <td className="py-2 pr-3">{h.historical_temp_mean_c}°C</td>
                    <td className="py-2 pr-3">{h.forecast_temp_mean_c}°C</td>
                    <td className="py-2 pr-3 font-semibold text-sky-300">
                      {h.temp_anomaly_mean_c > 0 ? "+" : ""}
                      {h.temp_anomaly_mean_c}°C
                    </td>
                    <td className="py-2 pr-3">{h.forecast_precip_total_mm} mm</td>
                    <td className="py-2 pr-3">{h.wind_deviation_kmh} km/h</td>
                    <td className="py-2">{h.pressure_deviation_hpa} hPa</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
