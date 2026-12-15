import React, { useState } from "react";
import { CheckCircle2, Eye, Play, ShieldCheck } from "lucide-react";
import { alertsApi, weatherApi } from "../services/weatherApi";
import { useApiData } from "../hooks/useApiData";
import { useAuth } from "../hooks/useAuth";
import RiskBadge from "../components/RiskBadge";
import { EmptyState, ErrorBanner, LoadingSpinner } from "../components/LoadingState";

export default function AlertsPage() {
  const [statusFilter, setStatusFilter] = useState("");
  const [locationFilter, setLocationFilter] = useState("");
  const [riskFilter, setRiskFilter] = useState("");
  const [selectedAlert, setSelectedAlert] = useState(null);
  const [actionMsg, setActionMsg] = useState("");
  const [generating, setGenerating] = useState(false);

  const { user } = useAuth();
  const { data: locations } = useApiData(() => weatherApi.getLocations(), []);
  const { data, loading, error, reload } = useApiData(
    () =>
      alertsApi.list({
        status: statusFilter || undefined,
        location: locationFilter || undefined,
        risk_category: riskFilter || undefined,
      }),
    [statusFilter, locationFilter, riskFilter]
  );

  const openDetails = async (alertId) => {
    try {
      const detail = await alertsApi.getById(alertId);
      setSelectedAlert(detail);
    } catch (err) {
      setActionMsg(err?.response?.data?.detail || "Failed to fetch alert detail.");
    }
  };

  const handleStatusChange = async (alertId, newStatus, acknowledged) => {
    setActionMsg("");
    try {
      const updated = await alertsApi.updateStatus(alertId, {
        status: newStatus,
        acknowledged,
        changed_by: user?.username || "operator",
        reason: `Dashboard action: ${newStatus}`,
      });
      setActionMsg(`Alert ${alertId} updated to ${updated.status}.`);
      reload();
      if (selectedAlert?.alert_id === alertId) {
        setSelectedAlert(updated);
      }
    } catch (err) {
      setActionMsg(err?.response?.data?.detail || "Failed to update alert.");
    }
  };

  const handleGenerateAlerts = async () => {
    setGenerating(true);
    setActionMsg("");
    try {
      const res = await alertsApi.generate({
        min_alert_score: 20.0,
        dataset_filter: "forecast",
      });
      setActionMsg(
        `Alert generation complete: created=${res.alerts_created}, updated=${res.alerts_updated}, duplicates_prevented=${res.duplicates_prevented}.`
      );
      reload();
    } catch (err) {
      setActionMsg(err?.response?.data?.detail || "Failed to generate alerts.");
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-100">
            Weather Alert Management (Module 7)
          </h2>
          <p className="text-xs text-slate-400">
            Deduplicated continuing-event alerts with acknowledgement, resolution,
            and full audit history.
          </p>
        </div>
        <button
          onClick={handleGenerateAlerts}
          disabled={generating}
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-xs font-semibold text-white"
        >
          <Play className="w-3.5 h-3.5" />
          {generating ? "Evaluating..." : "Run Alert Evaluation"}
        </button>
      </div>

      {actionMsg && (
        <div className="rounded-lg bg-sky-950/50 border border-sky-500/30 px-4 py-2.5 text-xs text-sky-200">
          {actionMsg}
        </div>
      )}

      {/* Filters */}
      <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-4 grid grid-cols-1 sm:grid-cols-3 gap-3">
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          className="px-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200"
        >
          <option value="">All Statuses</option>
          {["Active", "Updated", "Resolved"].map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>

        <select
          value={locationFilter}
          onChange={(e) => setLocationFilter(e.target.value)}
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
          value={riskFilter}
          onChange={(e) => setRiskFilter(e.target.value)}
          className="px-3 py-2 rounded-lg bg-[#060b16] border border-slate-700 text-xs text-slate-200"
        >
          <option value="">All Risk Categories</option>
          {["Extreme", "High", "Moderate", "Low"].map((r) => (
            <option key={r} value={r}>
              {r}
            </option>
          ))}
        </select>
      </div>

      {loading && <LoadingSpinner message="Loading weather alerts..." />}
      {error && <ErrorBanner message={error} onRetry={reload} />}
      {!loading && !error && (!data?.alerts || data.alerts.length === 0) && (
        <EmptyState title="No alerts match current filters" />
      )}

      {!loading && !error && data?.alerts?.length > 0 && (
        <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
          <div className="xl:col-span-2 rounded-xl bg-[#0f172a] border border-slate-800 p-4 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2 pr-3">Alert ID</th>
                  <th className="py-2 pr-3">Location</th>
                  <th className="py-2 pr-3">Event</th>
                  <th className="py-2 pr-3">Score</th>
                  <th className="py-2 pr-3">Risk</th>
                  <th className="py-2 pr-3">Status</th>
                  <th className="py-2">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {data.alerts.map((al) => (
                  <tr key={al.alert_id} className="hover:bg-slate-800/30">
                    <td className="py-2.5 pr-3 font-mono text-sky-300">
                      {al.alert_id}
                    </td>
                    <td className="py-2.5 pr-3 font-medium">{al.location_name}</td>
                    <td className="py-2.5 pr-3">{al.weather_event_type}</td>
                    <td className="py-2.5 pr-3 font-semibold">{al.risk_score}</td>
                    <td className="py-2.5 pr-3">
                      <RiskBadge label={al.risk_category} />
                    </td>
                    <td className="py-2.5 pr-3">
                      <RiskBadge label={al.status} />
                      {al.acknowledged && (
                        <span className="ml-1 text-[10px] text-emerald-400">
                          ✓ Ack
                        </span>
                      )}
                    </td>
                    <td className="py-2.5">
                      <div className="flex items-center gap-1.5">
                        <button
                          onClick={() => openDetails(al.alert_id)}
                          className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
                          title="View Details & History"
                        >
                          <Eye className="w-3.5 h-3.5" />
                        </button>
                        {!al.acknowledged && al.status !== "Resolved" && (
                          <button
                            onClick={() =>
                              handleStatusChange(al.alert_id, "Updated", true)
                            }
                            className="p-1.5 rounded bg-sky-500/20 hover:bg-sky-500/30 text-sky-300"
                            title="Acknowledge"
                          >
                            <ShieldCheck className="w-3.5 h-3.5" />
                          </button>
                        )}
                        {al.status !== "Resolved" && (
                          <button
                            onClick={() =>
                              handleStatusChange(al.alert_id, "Resolved", true)
                            }
                            className="p-1.5 rounded bg-emerald-500/20 hover:bg-emerald-500/30 text-emerald-300"
                            title="Resolve Alert"
                          >
                            <CheckCircle2 className="w-3.5 h-3.5" />
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-5 space-y-4">
            <h3 className="text-sm font-semibold text-slate-200">
              Alert Details & History
            </h3>
            {!selectedAlert ? (
              <p className="text-xs text-slate-400">
                Select an alert's eye icon to inspect full meteorological evidence
                and its audit history log.
              </p>
            ) : (
              <div className="space-y-3 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-mono font-bold text-sky-300">
                    {selectedAlert.alert_id}
                  </span>
                  <RiskBadge label={selectedAlert.status} />
                </div>
                <p className="text-slate-200">{selectedAlert.description}</p>
                <div className="bg-[#060b16] p-3 rounded-lg border border-slate-800 space-y-1">
                  <p>
                    <span className="text-slate-400">Duration:</span>{" "}
                    {selectedAlert.expected_duration_hours}h
                  </p>
                  <p>
                    <span className="text-slate-400">Track ID:</span>{" "}
                    {selectedAlert.track_id}
                  </p>
                  <p className="font-mono text-[11px] text-slate-400 break-all">
                    {selectedAlert.supporting_evidence}
                  </p>
                </div>
                <div>
                  <p className="font-semibold text-slate-300 mb-2">
                    Audit History ({selectedAlert.history_entries?.length || 0})
                  </p>
                  <div className="space-y-2 max-h-56 overflow-y-auto">
                    {(selectedAlert.history_entries || []).map((h) => (
                      <div
                        key={h.id}
                        className="p-2 rounded bg-[#060b16] border border-slate-800 text-[11px]"
                      >
                        <div className="flex justify-between">
                          <span className="font-semibold text-slate-200">
                            {h.previous_status || "NEW"} → {h.new_status}
                          </span>
                          <span className="text-slate-500">{h.changed_by}</span>
                        </div>
                        <p className="text-slate-400 mt-0.5">{h.change_reason}</p>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
