import React from "react";

const BADGE_STYLES = {
  Normal: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
  Low: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  "Low Risk": "bg-sky-500/15 text-sky-300 border-sky-500/30",
  Moderate: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  "Moderate Risk": "bg-amber-500/15 text-amber-300 border-amber-500/30",
  High: "bg-orange-500/15 text-orange-300 border-orange-500/30",
  "High Risk": "bg-orange-500/15 text-orange-300 border-orange-500/30",
  Severe: "bg-orange-500/15 text-orange-300 border-orange-500/30",
  Extreme: "bg-rose-500/20 text-rose-300 border-rose-500/40",
  "Extreme Risk": "bg-rose-500/20 text-rose-300 border-rose-500/40",
  Active: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  Updated: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  Resolved: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
};

export default function RiskBadge({ label }) {
  const style =
    BADGE_STYLES[label] || "bg-slate-700/60 text-slate-300 border-slate-600";
  return (
    <span
      className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium border ${style}`}
    >
      {label}
    </span>
  );
}
