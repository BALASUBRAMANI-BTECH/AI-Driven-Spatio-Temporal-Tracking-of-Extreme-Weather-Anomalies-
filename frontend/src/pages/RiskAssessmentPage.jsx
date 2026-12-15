import React, { useState } from "react";
import { riskApi, weatherApi } from "../services/weatherApi";
import { useApiData } from "../hooks/useApiData";
import RiskBadge from "../components/RiskBadge";
import { EmptyState, ErrorBanner, LoadingSpinner } from "../components/LoadingState";

export default function RiskAssessmentPage() {
  const [location, setLocation] = useState("");
  const [riskCat, setRiskCat] = useState("");
  const [datasetType, setDatasetType] = useState("forecast");
  const [expandedIdx, setExpandedIdx] = useState(null);

  const { data: locations } = useApiData(() => weatherApi.getLocations(), []);
  const { data: summary } = useApiData(() => riskApi.getSummary(), []);
  const { data: rows, loading, error, reload } = useApiData(
    () =>
      riskApi.getAssessments({
        location: location || undefined,
        risk_category: riskCat || undefined,
        dataset_type: datasetType || undefined,
        limit: 100,
      }),
    [location, riskCat, datasetType]
  );

  return (
    <div className="space-y-5">
      <div>
        <h2 className="text-xl font-bold text-slate-100">
          Weather Risk Assessment (Module 7)
        </h2>
        <p className="text-xs text-slate-400">
          {summary?.advisory_note ||
            "0-100 scoring bands: Normal (0-19), Low (20-39), Moderate (40-59), High (60-79), Extreme (80-100)."}
        </p>
      </div>

      {/* Filters */}
      <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4 grid grid-cols-1 sm:grid-cols-3 gap-3">
        <select
          value={location}
          onChange={(e) => setLocation(e.target.value)}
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
          value={riskCat}
          onChange={(e) => setRiskCat(e.target.value)}
          className="px-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200"
        >
          <option value="">All Risk Categories</option>
          {["Extreme", "High", "Moderate", "Low", "Normal"].map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>

        <select
          value={datasetType}
          onChange={(e) => setDatasetType(e.target.value)}
          className="px-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200"
        >
          <option value="forecast">Forecast Stream</option>
          <option value="historical">Historical Stream</option>
          <option value="">All Streams</option>
        </select>
      </div>

      {loading && <LoadingSpinner message="Loading risk assessments..." />}
      {error && <ErrorBanner message={error} onRetry={reload} />}
      {!loading && !error && (!rows || rows.length === 0) && (
        <EmptyState title="No risk assessment records match filters" />
      )}

      {!loading && !error && rows && rows.length > 0 && (
        <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="text-slate-400 border-b border-slate-800">
              <tr>
                <th className="py-2 pr-3">Location</th>
                <th className="py-2 pr-3">Forecast Timestamp</th>
                <th className="py-2 pr-3">Risk Score</th>
                <th className="py-2 pr-3">Category</th>
                <th className="py-2 pr-3">Weather Event Type</th>
                <th className="py-2 pr-3">Domain Sub-Scores (T/R/W/A)</th>
                <th className="py-2">Supporting Evidence</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {rows.map((r, idx) => (
                <React.Fragment key={`${r.location_name}-${r.timestamp}-${idx}`}>
                  <tr
                    className="hover:bg-slate-800/30 cursor-pointer"
                    onClick={() => setExpandedIdx(expandedIdx === idx ? null : idx)}
                  >
                    <td className="py-2.5 pr-3 font-medium">{r.location_name}</td>
                    <td className="py-2.5 pr-3 font-mono text-slate-400">
                      {new Date(r.timestamp).toISOString().slice(0, 16).replace("T", " ")}
                    </td>
                    <td className="py-2.5 pr-3 font-bold text-sky-300">
                      {r.risk_score.toFixed(2)} / 100
                    </td>
                    <td className="py-2.5 pr-3">
                      <RiskBadge label={r.risk_category} />
                    </td>
                    <td className="py-2.5 pr-3">{r.dominant_event_type}</td>
                    <td className="py-2.5 pr-3 font-mono text-slate-300">
                      {r.temperature_risk_score.toFixed(0)} /{" "}
                      {r.rainfall_risk_score.toFixed(0)} /{" "}
                      {r.wind_risk_score.toFixed(0)} /{" "}
                      {r.atmospheric_risk_score.toFixed(0)}
                    </td>
                    <td className="py-2.5 text-sky-400">
                      {expandedIdx === idx ? "Hide breakdown" : "Inspect calculation"}
                    </td>
                  </tr>
                  {expandedIdx === idx && (
                    <tr className="bg-[#060b16]">
                      <td colSpan={7} className="p-3 text-xs text-slate-300">
                        <p className="font-semibold text-slate-200 mb-1">
                          Risk Score Calculation & Evidence:
                        </p>
                        <p className="font-mono text-[11px] text-slate-300">
                          {r.score_explanation}
                        </p>
                        <p className="mt-1 text-[11px] text-slate-400">
                          Track ID: {r.track_id} | Anomaly Score:{" "}
                          {r.anomaly_score.toFixed(4)} | Meteorological Hazard:{" "}
                          {String(r.is_meteorological_hazard)}
                        </p>
                      </td>
                    </tr>
                  )}
                </React.Fragment>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
