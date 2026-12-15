"""Dashboard preview status report (CLI and lightweight HTML status page)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from config.settings import ALL_WEATHER_PARAMETERS, PARAMETER_UNITS


def format_cli_report(summary: dict[str, Any]) -> str:
    """Format a concise command-line status report for Module 1 collection."""
    api_status = summary.get("api_connection", {})
    connected = api_status.get("connected", False)
    status_label = "CONNECTED" if connected else "DISCONNECTED"
    latency = api_status.get("latency_ms")
    latency_str = f"{latency} ms" if latency is not None else "N/A"

    datasets = summary.get("datasets", {})
    total_records = sum(int(ds.get("records", 0)) for ds in datasets.values())
    params = summary.get("weather_parameters", list(ALL_WEATHER_PARAMETERS))

    lines = [
        "=" * 72,
        "MODULE 1: WEATHER DATA COLLECTION - STATUS REPORT",
        "=" * 72,
        f"API Connection Status      : {status_label} (HTTP {api_status.get('status_code', 'N/A')}, latency: {latency_str})",
        f"Locations Configured       : {summary.get('locations_configured', 0)}",
        f"Locations Collected        : {summary.get('locations_collected', 0)}",
        f"Total Weather Records      : {total_records}",
        f"Latest Collection Timestamp: {summary.get('latest_collection_timestamp', 'N/A')}",
        f"Weather Parameters ({len(params)})     : {', '.join(params)}",
        "-" * 72,
        "Datasets Collected (Forecast & Historical kept strictly separate):",
    ]

    for ds_name, ds_info in datasets.items():
        lines.append(
            f"  - {ds_name:<15} | records={ds_info.get('records', 0):<5} | "
            f"locations={ds_info.get('locations', 0):<2} | "
            f"missing_handled={ds_info.get('missing_values_handled', 0)} | "
            f"dups_removed={ds_info.get('duplicates_removed', 0)}"
        )
        if ds_info.get("csv_path"):
            lines.append(f"    CSV: {ds_info['csv_path']}")

    errors = summary.get("errors", [])
    if errors:
        lines.append("-" * 72)
        lines.append(f"Warnings / Errors ({len(errors)}):")
        for err in errors:
            lines.append(f"  * {err}")

    lines.append("=" * 72)
    return "\n".join(lines)


def write_status_html_preview(
    summary: dict[str, Any], output_path: str | Path
) -> Path:
    """Write a minimal static HTML status preview page (not Module 8's dashboard)."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    api_status = summary.get("api_connection", {})
    connected = bool(api_status.get("connected", False))
    badge_color = "#15803d" if connected else "#b91c1c"
    status_text = "Connected" if connected else "Disconnected"
    datasets = summary.get("datasets", {})
    total_records = sum(int(ds.get("records", 0)) for ds in datasets.values())
    params = summary.get("weather_parameters", list(ALL_WEATHER_PARAMETERS))

    dataset_rows = "\n".join(
        f"<tr><td>{html.escape(str(name))}</td>"
        f"<td>{int(info.get('records', 0))}</td>"
        f"<td>{int(info.get('locations', 0))}</td>"
        f"<td>{int(info.get('missing_values_handled', 0))}</td>"
        f"<td>{html.escape(str(info.get('csv_path', '')))}</td></tr>"
        for name, info in datasets.items()
    )
    param_items = "\n".join(
        f"<li><code>{html.escape(p)}</code> ({html.escape(PARAMETER_UNITS.get(p, ''))})</li>"
        for p in params
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Module 1 - Weather Data Collection Status</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 880px; color: #1e293b; background: #f8fafc; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1.25rem 1.5rem; margin-bottom: 1rem; }}
    .badge {{ display: inline-block; padding: 0.25rem 0.65rem; border-radius: 999px; color: #fff; font-weight: 600; background: {badge_color}; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 0.75rem; }}
    .metric {{ background: #f1f5f9; border-radius: 8px; padding: 0.75rem; }}
    .metric strong {{ display: block; font-size: 1.3rem; margin-top: 0.25rem; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 0.5rem; }}
    th, td {{ text-align: left; padding: 0.5rem; border-bottom: 1px solid #e2e8f0; font-size: 0.9rem; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Module 1: Weather Data Collection Status Preview</h1>
    <p>API Connection: <span class="badge">{status_text}</span>
       (Latency: {html.escape(str(api_status.get("latency_ms", "N/A")))} ms)</p>
    <div class="grid">
      <div class="metric">Locations Collected<strong>{int(summary.get("locations_collected", 0))}</strong></div>
      <div class="metric">Total Weather Records<strong>{total_records}</strong></div>
      <div class="metric">Parameters Collected<strong>{len(params)}</strong></div>
      <div class="metric">Latest Collection (UTC)<strong>{html.escape(str(summary.get("latest_collection_timestamp", "N/A")))}</strong></div>
    </div>
  </div>
  <div class="card">
    <h2>Datasets Collected</h2>
    <table>
      <thead><tr><th>Dataset Type</th><th>Records</th><th>Locations</th><th>Missing Handled</th><th>CSV Output</th></tr></thead>
      <tbody>{dataset_rows}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>Weather Parameters Collected</h2>
    <ul>{param_items}</ul>
  </div>
</body>
</html>
"""
    path.write_text(page, encoding="utf-8")
    return path
