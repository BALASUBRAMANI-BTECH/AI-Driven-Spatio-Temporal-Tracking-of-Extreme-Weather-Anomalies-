import React from "react";
import {
  anomaliesApi,
  forecastApi,
  riskApi,
} from "../services/weatherApi";
import { useApiData } from "../hooks/useApiData";
import PlotlyChart from "../components/PlotlyChart";
import { ErrorBanner, LoadingSpinner } from "../components/LoadingState";

export default function AnalyticsPage() {
  const { data: fcRows, loading, error, reload } = useApiData(
    () => forecastApi.list(),
    []
  );
  const { data: anomSummary } = useApiData(() => anomaliesApi.summary(), []);
  const { data: riskSummary } = useApiData(() => riskApi.getSummary(), []);

  if (loading) return <LoadingSpinner message="Building interactive analytics..." />;
  if (error) return <ErrorBanner message={error} onRetry={reload} />;

  const rows = fcRows || [];
  const byLoc = {};
  rows.forEach((r) => {
    if (!byLoc[r.location_name]) byLoc[r.location_name] = [];
    byLoc[r.location_name].push(r);
  });

  const tempTraces = Object.entries(byLoc).map(([loc, items]) => ({
    type: "scatter",
    mode: "lines",
    name: loc,
    x: items.map((i) => i.timestamp),
    y: items.map((i) => i.temperature_2m),
  }));

  const windTraces = Object.entries(byLoc).map(([loc, items]) => ({
    type: "scatter",
    mode: "lines",
    name: loc,
    x: items.map((i) => i.timestamp),
    y: items.map((i) => i.wind_speed_10m),
  }));

  const riskDist = riskSummary?.risk_category_distribution || {};
  const sevDist = anomSummary?.severity_distribution || {};
  const locAnom = anomSummary?.by_location || [];
  const fcAnomalies = rows.filter((r) => r.anomaly_prediction === 1);

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-xl font-bold text-slate-100">
          Weather & Anomaly Analytics (Plotly)
        </h2>
        <p className="text-xs text-slate-400">
          Interactive multi-city trends, rainfall & anomaly distributions, risk
          breakdowns, and forecast anomaly timeline.
        </p>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
          <h3 className="text-sm font-semibold text-slate-200 mb-2">
            Temperature Trends Across Cities
          </h3>
          <PlotlyChart
            data={tempTraces}
            layout={{ yaxis: { title: "Temperature (°C)" } }}
          />
        </div>

        <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
          <h3 className="text-sm font-semibold text-slate-200 mb-2">
            Wind Speed Trends Across Cities
          </h3>
          <PlotlyChart
            data={windTraces}
            layout={{ yaxis: { title: "Wind Speed (km/h)" } }}
          />
        </div>

        <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
          <h3 className="text-sm font-semibold text-slate-200 mb-2">
            Rainfall Distribution (Hourly Forecast)
          </h3>
          <PlotlyChart
            data={[
              {
                type: "histogram",
                x: rows.map((r) => r.precipitation),
                marker: { color: "#0ea5e9" },
              },
            ]}
            layout={{
              xaxis: { title: "Precipitation (mm/h)" },
              yaxis: { title: "Hours" },
            }}
          />
        </div>

        <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
          <h3 className="text-sm font-semibold text-slate-200 mb-2">
            Weather Anomaly Severity Distribution
          </h3>
          <PlotlyChart
            data={[
              {
                type: "pie",
                labels: Object.keys(sevDist),
                values: Object.values(sevDist),
                hole: 0.45,
              },
            ]}
          />
        </div>

        <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
          <h3 className="text-sm font-semibold text-slate-200 mb-2">
            Risk Category Distribution
          </h3>
          <PlotlyChart
            data={[
              {
                type: "bar",
                x: Object.keys(riskDist),
                y: Object.values(riskDist),
                marker: { color: "#38bdf8" },
              },
            ]}
            layout={{ yaxis: { title: "Assessed Records" } }}
          />
        </div>

        <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
          <h3 className="text-sm font-semibold text-slate-200 mb-2">
            Location-Wise Anomaly Comparison
          </h3>
          <PlotlyChart
            data={[
              {
                type: "bar",
                x: locAnom.map((l) => l.location_name),
                y: locAnom.map((l) => l.anomalies),
                marker: { color: "#f59e0b" },
              },
            ]}
            layout={{ yaxis: { title: "Detected Anomalies" } }}
          />
        </div>
      </div>

      <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
        <h3 className="text-sm font-semibold text-slate-200 mb-2">
          Forecast Anomaly Timeline (Module 6 Isolation Forest)
        </h3>
        <PlotlyChart
          height={320}
          data={[
            {
              type: "scatter",
              mode: "markers",
              x: fcAnomalies.map((r) => r.timestamp),
              y: fcAnomalies.map((r) => r.anomaly_score),
              text: fcAnomalies.map(
                (r) => `${r.location_name} (${r.risk_classification})`
              ),
              marker: { size: 9, color: "#ef4444" },
            },
          ]}
          layout={{
            xaxis: { title: "Forecast Timestamp (UTC)" },
            yaxis: { title: "Anomaly Score [0, 1]" },
          }}
        />
      </div>
    </div>
  );
}
