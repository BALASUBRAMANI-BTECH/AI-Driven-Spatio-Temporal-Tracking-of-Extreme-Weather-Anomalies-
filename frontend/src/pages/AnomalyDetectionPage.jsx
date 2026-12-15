import React, { useState } from "react";
import { ChevronLeft, ChevronRight, Search } from "lucide-react";
import { anomaliesApi, weatherApi } from "../services/weatherApi";
import { useApiData } from "../hooks/useApiData";
import RiskBadge from "../components/RiskBadge";
import { EmptyState, ErrorBanner, LoadingSpinner } from "../components/LoadingState";

export default function AnomalyDetectionPage() {
  const [search, setSearch] = useState("");
  const [location, setLocation] = useState("");
  const [severity, setSeverity] = useState("");
  const [anomalyOnly, setAnomalyOnly] = useState(false);
  const [sortBy, setSortBy] = useState("anomaly_score");
  const [sortDir, setSortDir] = useState("desc");
  const [page, setPage] = useState(1);
  const pageSize = 20;

  const { data: locations } = useApiData(() => weatherApi.getLocations(), []);
  const { data: summary } = useApiData(() => anomaliesApi.summary(), []);
  const { data, loading, error, reload } = useApiData(
    () =>
      anomaliesApi.list({
        search: search || undefined,
        location: location || undefined,
        severity: severity || undefined,
        anomaly_only: anomalyOnly,
        sort_by: sortBy,
        sort_dir: sortDir,
        page,
        page_size: pageSize,
      }),
    [search, location, severity, anomalyOnly, sortBy, sortDir, page]
  );

  const totalPages = Math.max(1, Math.ceil((data?.total || 0) / pageSize));

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-100">
            AI Anomaly Detection (Module 4)
          </h2>
          <p className="text-xs text-slate-400">
            Isolation Forest predictions: {summary?.detected_anomalies ?? 0} anomalies
            out of {summary?.total_records ?? 0} observations (
            {summary?.anomaly_rate_pct ?? 0}%).
          </p>
        </div>
      </div>

      {/* Controls */}
      <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-3">
        <div className="relative lg:col-span-2">
          <Search className="w-4 h-4 text-slate-500 absolute left-3 top-2.5" />
          <input
            type="text"
            placeholder="Search city, drivers, severity..."
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(1);
            }}
            className="w-full pl-9 pr-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200"
          />
        </div>

        <select
          value={location}
          onChange={(e) => {
            setLocation(e.target.value);
            setPage(1);
          }}
          className="px-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200"
        >
          <option value="">All Locations</option>
          {(locations || []).map((l) => (
            <option key={l.location_name} value={l.location_name}>
              {l.location_name}
            </option>
          ))}
        </select>

        <select
          value={severity}
          onChange={(e) => {
            setSeverity(e.target.value);
            setPage(1);
          }}
          className="px-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200"
        >
          <option value="">All Severities</option>
          {["Normal", "Moderate", "Severe", "Extreme"].map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>

        <select
          value={`${sortBy}:${sortDir}`}
          onChange={(e) => {
            const [col, dir] = e.target.value.split(":");
            setSortBy(col);
            setSortDir(dir);
            setPage(1);
          }}
          className="px-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200"
        >
          <option value="anomaly_score:desc">Score (High → Low)</option>
          <option value="anomaly_score:asc">Score (Low → High)</option>
          <option value="timestamp:desc">Timestamp (Newest)</option>
          <option value="temperature_2m:desc">Temperature (High → Low)</option>
        </select>

        <label className="flex items-center gap-2 px-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200 cursor-pointer">
          <input
            type="checkbox"
            checked={anomalyOnly}
            onChange={(e) => {
              setAnomalyOnly(e.target.checked);
              setPage(1);
            }}
            className="accent-sky-500"
          />
          Anomalies Only (1)
        </label>
      </div>

      {loading && <LoadingSpinner message="Querying anomaly detections..." />}
      {error && <ErrorBanner message={error} onRetry={reload} />}
      {!loading && !error && (!data?.items || data.items.length === 0) && (
        <EmptyState title="No matching observations" />
      )}

      {!loading && !error && data?.items?.length > 0 && (
        <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-3">Timestamp (UTC)</th>
                  <th className="py-2 pr-3">Location</th>
                  <th className="py-2 pr-3">Stream</th>
                  <th className="py-2 pr-3">Pred</th>
                  <th className="py-2 pr-3">Score</th>
                  <th className="py-2 pr-3">Severity</th>
                  <th className="py-2 pr-3">Temp / Rain / Wind</th>
                  <th className="py-2">Drivers / Category</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {data.items.map((row, idx) => (
                  <tr key={`${row.location_name}-${row.timestamp}-${idx}`} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-3 font-mono text-slate-300">
                      {new Date(row.timestamp).toISOString().slice(0, 16).replace("T", " ")}
                    </td>
                    <td className="py-2 pr-3 font-medium">
                      {row.location_name}
                      <span className="block text-[10px] text-slate-500">
                        {row.latitude.toFixed(2)}, {row.longitude.toFixed(2)}
                      </span>
                    </td>
                    <td className="py-2 pr-3 capitalize text-slate-400">
                      {row.dataset_type}
                    </td>
                    <td className="py-2 pr-3">
                      <span
                        className={`px-2 py-0.5 rounded text-[11px] font-semibold ${
                          row.anomaly_prediction === 1
                            ? "bg-rose-500/20 text-rose-300"
                            : "bg-slate-800 text-slate-400"
                        }`}
                      >
                        {row.anomaly_prediction === 1 ? "1 (Anomaly)" : "0 (Normal)"}
                      </span>
                    </td>
                    <td className="py-2 pr-3 font-semibold text-sky-300">
                      {row.anomaly_score.toFixed(4)}
                    </td>
                    <td className="py-2 pr-3">
                      <RiskBadge label={row.severity_level} />
                    </td>
                    <td className="py-2 pr-3 text-slate-300">
                      {row.temperature_2m.toFixed(1)}°C / {row.precipitation.toFixed(1)}mm /{" "}
                      {row.wind_speed_10m.toFixed(1)}km/h
                    </td>
                    <td className="py-2 text-slate-400">{row.anomaly_drivers}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-4 flex items-center justify-between text-xs text-slate-400">
            <span>
              Showing page {page} of {totalPages} ({data.total} total records)
            </span>
            <div className="flex items-center gap-2">
              <button
                disabled={page <= 1}
                onClick={() => setPage((p) => p - 1)}
                className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button
                disabled={page >= totalPages}
                onClick={() => setPage((p) => p + 1)}
                className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
