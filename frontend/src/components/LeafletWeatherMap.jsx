import React, { useEffect, useRef } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";

const RISK_HEX = {
  Normal: "#22c55e",
  Low: "#38bdf8",
  Moderate: "#f59e0b",
  High: "#f97316",
  Extreme: "#ef4444",
};

export default function LeafletWeatherMap({
  points = [],
  clusters = [],
  onSelectPoint,
  height = 460,
}) {
  const mapElRef = useRef(null);
  const mapInstanceRef = useRef(null);
  const layerGroupRef = useRef(null);

  useEffect(() => {
    if (!mapElRef.current || mapInstanceRef.current) return;

    const map = L.map(mapElRef.current, {
      center: [17.5, 77.5],
      zoom: 5,
    });

    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap contributors",
      maxZoom: 18,
    }).addTo(map);

    const layerGroup = L.layerGroup().addTo(map);
    mapInstanceRef.current = map;
    layerGroupRef.current = layerGroup;

    return () => {
      map.remove();
      mapInstanceRef.current = null;
      layerGroupRef.current = null;
    };
  }, []);

  useEffect(() => {
    const layerGroup = layerGroupRef.current;
    const map = mapInstanceRef.current;
    if (!layerGroup || !map) return;

    layerGroup.clearLayers();

    clusters.slice(0, 15).forEach((clu) => {
      const lat = Number(clu.centroid_latitude);
      const lon = Number(clu.centroid_longitude);
      if (Number.isNaN(lat) || Number.isNaN(lon)) return;
      L.circle([lat, lon], {
        radius: Math.max(25000, Number(clu.spatial_span_km || 0) * 500),
        color: "#818cf8",
        weight: 1.5,
        dashArray: "4 4",
        fillOpacity: 0.08,
      })
        .bindTooltip(`${clu.cluster_id}: ${clu.anomaly_count} anomalies`)
        .addTo(layerGroup);
    });

    const bounds = [];
    points.forEach((pt) => {
      const lat = Number(pt.latitude);
      const lon = Number(pt.longitude);
      if (Number.isNaN(lat) || Number.isNaN(lon)) return;
      bounds.push([lat, lon]);

      const risk = pt.risk_category || pt.severity_level || "Normal";
      const color = RISK_HEX[risk] || "#38bdf8";
      const marker = L.circleMarker([lat, lon], {
        radius: 10 + Math.min(10, Number(pt.anomaly_score || 0) * 10),
        color,
        fillColor: color,
        fillOpacity: 0.78,
        weight: 2,
      });

      marker.bindPopup(
        `<div style="min-width:190px;color:#0f172a;">
          <strong>${pt.location_name}</strong><br/>
          Coords: ${lat.toFixed(4)}, ${lon.toFixed(4)}<br/>
          Risk: <b>${risk}</b> (${pt.risk_score ?? "N/A"})<br/>
          Anomaly Score: ${Number(pt.anomaly_score || 0).toFixed(3)}<br/>
          Temp: ${Number(pt.temperature_2m || 0).toFixed(1)} °C | Rain: ${Number(pt.precipitation || 0).toFixed(1)} mm<br/>
          Wind: ${Number(pt.wind_speed_10m || 0).toFixed(1)} km/h
        </div>`
      );

      marker.on("click", () => {
        if (onSelectPoint) onSelectPoint(pt);
      });
      marker.addTo(layerGroup);
    });

    if (bounds.length >= 2) {
      map.fitBounds(bounds, { padding: [35, 35], maxZoom: 6 });
    }
  }, [points, clusters, onSelectPoint]);

  return (
    <div
      ref={mapElRef}
      style={{ height }}
      className="w-full rounded-xl border border-slate-800 overflow-hidden z-0"
    />
  );
}
