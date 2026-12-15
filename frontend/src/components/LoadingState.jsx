import React from "react";
import { AlertCircle, Inbox, Loader2 } from "lucide-react";

export function LoadingSpinner({ message = "Loading telemetry data..." }) {
  return (
    <div className="flex flex-col items-center justify-center py-14 text-slate-400">
      <Loader2 className="w-8 h-8 animate-spin text-sky-400 mb-3" />
      <p className="text-sm">{message}</p>
    </div>
  );
}

export function ErrorBanner({ message, onRetry }) {
  return (
    <div className="rounded-xl bg-rose-950/40 border border-rose-500/40 p-4 flex items-center justify-between gap-4 text-rose-200">
      <div className="flex items-center gap-3">
        <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
        <p className="text-sm">{message}</p>
      </div>
      {onRetry && (
        <button
          onClick={onRetry}
          className="px-3 py-1.5 rounded-lg bg-rose-500/20 hover:bg-rose-500/30 text-xs font-medium text-rose-200 border border-rose-500/40"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({ title = "No records found", subtitle = "Try adjusting your filters." }) {
  return (
    <div className="rounded-xl bg-[#0f172a] border border-slate-800 p-10 flex flex-col items-center text-center text-slate-400">
      <Inbox className="w-9 h-9 text-slate-500 mb-2" />
      <p className="text-sm font-medium text-slate-200">{title}</p>
      <p className="text-xs mt-1">{subtitle}</p>
    </div>
  );
}
