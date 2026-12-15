import React, { useMemo, useState } from "react";
import { trackingApi } from "../services/weatherApi";
import { useApiData } from "../hooks/useApiData";
import LeafletWeatherMap from "../components/LeafletWeatherMap";
import PlotlyChart from "../components/PlotlyChart";
import RiskBadge from "../components/RiskBadge";
import { EmptyState, ErrorBanner, LoadingSpinner } from "../components/LoadingState";

export default function TrackingPage() {
  const [datasetType, setDatasetType] = useState("forecast");
  const [timeIndex, setTimeIndex] = useState(null);

  const { data, loading, error, reload } = useApiData(
    () => trackingApi.list({ dataset_type: datasetType || undefined }),
    [datasetType]
  );

  const items = data?.items || [];
  const uniqueTimestamps = useMemo(() => {
    return Array.from(new Set(items.map((r) => r.timestamp))).sort();
  }, [items]);

  const activeIdx =
    timeIndex === null
      ? Math.max(0, uniqueTimestamps.length - 1)
      : Math.min(timeIndex, Math.max(0, uniqueTimestamps.length - 1));
  const selectedTimestamp = uniqueTimestamps[activeIdx] || null;

  const visibleItems = useMemo(() => {
    if (!selectedTimestamp) return items;
    return items.filter((r) => r.timestamp <= selectedTimestamp);
  }, [items, selectedTimestamp]);

  // Collapse per track for summary table
  const trackSummaries = useMemo(() => {
    const map = new Map();
    visibleItems.forEach((r) => {
      if (!map.has(r.track_id)) {
        map.set(r.track_id, {
          track_id: r.track_id,
          cluster_id: r.cluster_id,
          locations: new Set([r.location_name]),
          start_time: r.timestamp,
          last_time: r.timestamp,
          max_score: r.anomaly_score,
          score_trend: r.score_trend,
          severity_progression: r.severity_progression,
          movement_status: r.movement_status,
          movement_speed_kmh: r.movement_speed_kmh,
          movement_direction_deg: r.movement_direction_deg,
          steps: 1,
        });
      } else {
        const cur = map.get(r.track_id);
        cur.locations.add(r.location_name);
        cur.last_time = r.timestamp;
        cur.max_score = Math.max(cur.max_score, r.anomaly_score);
        cur.steps += 1;
      }
    });
    return Array.from(map.values()).map((t) => ({
      ...t,
      locationsLabel: Array.from(t.locations).join(", "),
    }));
  }, [visibleItems]);

  const mov = data?.movement_analysis || {};

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-100">
            Spatio-Temporal Anomaly Tracking (Module 5)
          </h2>
          <p className="text-xs text-slate-400">
            {data?.count ?? 0} tracked anomalies across {data?.unique_tracks ?? 0}{" "}
            tracks | Movement status:{" "}
            <span className="text-sky-300 font-medium">
              {mov.status || "insufficient_spatial_coverage"}
            </span>
          </p>
        </div>

        <select
          value={datasetType}
          onChange={(e) => {
            setDatasetType(e.target.value);
            setTimeIndex(null);
          }}
          className="px-3 py-2 rounded-lg bg-[#0f172a] border border-slate-700 text-xs text-slate-200"
        >
          <option value="forecast">Forecast Stream</option>
          <option value="historical">Historical Stream</option>
          <option value="">All Streams</option>
        </select>
      </div>

      {!mov.spatial_coverage_sufficient && (
        <div className="rounded-xl bg-amber-950/30 border border-amber-500/30 px-4 py-3 text-xs text-amber-200">
          Sparse isolated city stations detected: Module 5 reports{" "}
          <code>insufficient_spatial_coverage</code> rather than inventing storm
          movement trajectories.
        </div>
      )}

      {loading && <LoadingSpinner message="Loading spatio-temporal tracks..." />}
      {error && <ErrorBanner message={error} onRetry={reload} />}
      {!loading && !error && items.length === 0 && (
        <EmptyState title="No tracking records available" />
      )}

      {!loading && !error && items.length > 0 && (
        <>
          {/* Time Slider */}
          <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-slate-300">
                Temporal Replay Horizon Slider
              </span>
              <span className="font-mono text-sky-300">
                Up to:{" "}
                {selectedTimestamp
                  ? new Date(selectedTimestamp).toISOString().slice(0, 16).replace("T", " ")
                  : "All"}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={Math.max(0, uniqueTimestamps.length - 1)}
              value={activeIdx}
              onChange={(e) => setTimeIndex(Number(e.target.value))}
              className="w-full accent-sky-500"
            />
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
            <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
              <h3 className="text-sm font-semibold text-slate-200 mb-3">
                Spatial Distribution & DBSCAN Clusters
              </h3>
              <LeafletWeatherMap
                points={visibleItems.slice(-60)}
                clusters={data?.clusters || []}
                height={360}
              />
            </div>

            <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4">
              <h3 className="text-sm font-semibold text-slate-200 mb-3">
                Anomaly Intensity Evolution
              </h3>
              <PlotlyChart
                height={360}
                data={[
                  {
                    type: "scatter",
                    mode: "markers",
                    x: visibleItems.map((r) => r.timestamp),
                    y: visibleItems.map((r) => r.anomaly_score),
                    text: visibleItems.map(
                      (r) => `${r.location_name} (${r.track_id})`
                    ),
                    marker: {
                      size: 8,
                      color: visibleItems.map((r) => r.anomaly_score),
                      colorscale: "YlOrRd",
                    },
                  },
                ]}
                layout={{
                  xaxis: { title: "UTC Timestamp" },
                  yaxis: { title: "Anomaly Score" },
                }}
              />
            </div>
          </div>

          <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4 overflow-x-auto">
            <h3 className="text-sm font-semibold text-slate-200 mb-3">
              Tracked Anomaly Sequences
            </h3>
            <table className="w-full text-left text-xs">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-3">Track ID</th>
                  <th className="py-2 pr-3">Cluster ID</th>
                  <th className="py-2 pr-3">Location(s)</th>
                  <th className="py-2 pr-3">Start Time</th>
                  <th className="py-2 pr-3">Last Observed</th>
                  <th className="py-2 pr-3">Trend / Max Score</th>
                  <th className="py-2 pr-3">Severity Progression</th>
                  <th className="py-2">Movement</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {trackSummaries.map((trk) => (
                  <tr key={trk.track_id} className="hover:bg-slate-800/30">
                    <td className="py-2 pr-3 font-mono text-sky-300">
                      {trk.track_id}
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-300">
                      {trk.cluster_id}
                    </td>
                    <td className="py-2 pr-3 font-medium">{trk.locationsLabel}</td>
                    <td className="py-2 pr-3 font-mono text-slate-400">
                      {new Date(trk.start_time).toISOString().slice(0, 16).replace("T", " ")}
                    </td>
                    <td className="py-2 pr-3 font-mono text-slate-400">
                      {new Date(trk.last_time).toISOString().slice(0, 16).replace("T", " ")}
                    </td>
                    <td className="py-2 pr-3">
                      <span className="capitalize">{trk.score_trend}</span> (
                      {trk.max_score.toFixed(3)})
                    </td>
                    <td className="py-2 pr-3 text-slate-300">
                      {trk.severity_progression}
                    </td>
                    <td className="py-2 text-slate-400">
                      {trk.movement_status === "estimated"
                        ? `${trk.movement_speed_kmh} km/h @ ${trk.movement_direction_deg}°`
                        : "Insufficient coverage"}
                    </td>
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
