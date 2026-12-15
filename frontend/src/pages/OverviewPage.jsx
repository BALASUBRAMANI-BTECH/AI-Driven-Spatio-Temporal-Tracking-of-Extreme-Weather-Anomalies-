import React, { useState } from "react";
import {
  Activity,
  AlertOctagon,
  Bell,
  Database,
  Flame,
  MapPin,
  RefreshCw,
} from "lucide-react";
import { Link } from "react-router-dom";
import {
  alertsApi,
  dashboardApi,
  weatherApi,
} from "../services/weatherApi";
import { useApiData } from "../hooks/useApiData";
import StatCard from "../components/StatCard";
import RiskBadge from "../components/RiskBadge";
import PlotlyChart from "../components/PlotlyChart";
import LeafletWeatherMap from "../components/LeafletWeatherMap";
import { ErrorBanner, LoadingSpinner } from "../components/LoadingState";

export default function OverviewPage() {
  const [syncing, setSyncing] = useState(false);
  const [syncMessage, setSyncMessage] = useState("");

  const {
    data: summary,
    loading,
    error,
    reload: reloadSummary,
  } = useApiData(() => dashboardApi.getSummary(), []);

  const { data: activeAlerts, reload: reloadAlerts } = useApiData(
    () => alertsApi.listActive(),
    []
  );
  const { data: mapPoints, reload: reloadMap } = useApiData(
    () => weatherApi.getLatest(),
    []
  );

  const handleSync = async () => {
    setSyncing(true);
    setSyncMessage("");
    try {
      const res = await dashboardApi.syncPipeline();
      setSyncMessage(
        `Database synced: ${res.counts?.weather_observations ?? 0} observations, ${res.counts?.anomaly_tracks ?? 0} tracks.`
      );
      reloadSummary();
      reloadAlerts();
      reloadMap();
    } catch (err) {
      setSyncMessage(err?.response?.data?.detail || "Sync failed.");
    } finally {
      setSyncing(false);
    }
  };

  if (loading) return <LoadingSpinner message="Loading dashboard overview..." />;
  if (error) return <ErrorBanner message={error} onRetry={reloadSummary} />;

  const riskDist = summary?.risk_category_distribution || {};
  const riskLabels = Object.keys(riskDist);
  const riskValues = Object.values(riskDist);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-100">System Overview</h2>
          <p className="text-xs text-slate-400">
            Forecast horizon: {summary?.forecast_horizon_days ?? 0} days | Spatial
            topology: {summary?.spatial_coverage_status || "N/A"}
          </p>
        </div>
        <button
          onClick={handleSync}
          disabled={syncing}
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-xs font-semibold text-white"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${syncing ? "animate-spin" : ""}`} />
          {syncing ? "Syncing..." : "Sync Modules to DB"}
        </button>
      </div>

      {syncMessage && (
        <div className="rounded-lg bg-sky-950/50 border border-sky-500/30 px-4 py-2.5 text-xs text-sky-200">
          {syncMessage}
        </div>
      )}

      {/* Required 6 KPI Summary Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-4">
        <StatCard
          title="Total Monitored Locations"
          value={summary?.total_monitored_locations ?? 0}
          subtitle="Configured Indian weather stations"
          icon={MapPin}
          accent="sky"
        />
        <StatCard
          title="Total Weather Records"
          value={(summary?.total_weather_records ?? 0).toLocaleString()}
          subtitle="Historical + medium-range forecast"
          icon={Database}
          accent="emerald"
        />
        <StatCard
          title="Total Detected Anomalies"
          value={summary?.total_detected_anomalies ?? 0}
          subtitle="Module 4 Isolation Forest predictions"
          icon={Activity}
          accent="amber"
        />
        <StatCard
          title="Active Weather Alerts"
          value={summary?.active_weather_alerts ?? 0}
          subtitle="Deduplicated Active / Updated alerts"
          icon={Bell}
          accent="orange"
        />
        <StatCard
          title="High-Risk Events"
          value={summary?.high_risk_events ?? 0}
          subtitle="Advisory score band 60-79"
          icon={Flame}
          accent="orange"
        />
        <StatCard
          title="Extreme-Risk Events"
          value={summary?.extreme_risk_events ?? 0}
          subtitle="Advisory score band 80-100"
          icon={AlertOctagon}
          accent="rose"
        />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-5">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-slate-200">
              Station Risk Map
            </h3>
            <Link to="/map" className="text-xs text-sky-400 hover:underline">
              Open Full Map
            </Link>
          </div>
          <LeafletWeatherMap points={mapPoints || []} height={330} />
        </div>

        <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-5">
          <h3 className="text-sm font-semibold text-slate-200 mb-3">
            Risk Category Distribution (0-100 Bands)
          </h3>
          <PlotlyChart
            height={330}
            data={[
              {
                type: "bar",
                x: riskLabels,
                y: riskValues,
                marker: {
                  color: riskLabels.map((lbl) =>
                    lbl === "Extreme"
                      ? "#ef4444"
                      : lbl === "High"
                      ? "#f97316"
                      : lbl === "Moderate"
                      ? "#f59e0b"
                      : lbl === "Low"
                      ? "#38bdf8"
                      : "#22c55e"
                  ),
                },
              },
            ]}
            layout={{
              xaxis: { title: "Risk Category" },
              yaxis: { title: "Records" },
            }}
          />
        </div>
      </div>

      {/* Top Active Alerts Table */}
      <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-5">
        <div className="flex items-center justify-between mb-4">
          <h3 className="text-sm font-semibold text-slate-200">
            Top Active Weather Alerts
          </h3>
          <Link to="/alerts" className="text-xs text-sky-400 hover:underline">
            Manage All Alerts
          </Link>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-4">Alert ID</th>
                <th className="py-2 pr-4">Location</th>
                <th className="py-2 pr-4">Event Type</th>
                <th className="py-2 pr-4">Risk Score</th>
                <th className="py-2 pr-4">Category</th>
                <th className="py-2 pr-4">Forecast Onset</th>
                <th className="py-2">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {(activeAlerts?.alerts || []).slice(0, 8).map((al) => (
                <tr key={al.alert_id} className="hover:bg-slate-800/30">
                  <td className="py-2.5 pr-4 font-mono text-sky-300">
                    {al.alert_id}
                  </td>
                  <td className="py-2.5 pr-4 font-medium">{al.location_name}</td>
                  <td className="py-2.5 pr-4">{al.weather_event_type}</td>
                  <td className="py-2.5 pr-4 font-semibold">{al.risk_score}</td>
                  <td className="py-2.5 pr-4">
                    <RiskBadge label={al.risk_category} />
                  </td>
                  <td className="py-2.5 pr-4 text-slate-400">
                    {new Date(al.forecast_timestamp).toISOString().slice(0, 16).replace("T", " ")}
                  </td>
                  <td className="py-2.5">
                    <RiskBadge label={al.status} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
