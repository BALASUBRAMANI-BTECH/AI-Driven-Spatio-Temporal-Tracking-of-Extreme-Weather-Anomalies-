import React, { useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";

export default function PlotlyChart({ data, layout = {}, height = 340 }) {
  const containerRef = useRef(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const mergedLayout = {
      paper_bgcolor: "rgba(15, 23, 42, 0)",
      plot_bgcolor: "rgba(15, 23, 42, 0.45)",
      font: { color: "#cbd5e1", family: "Inter, system-ui, sans-serif", size: 12 },
      margin: { t: 40, r: 20, b: 48, l: 55 },
      xaxis: { gridcolor: "#1e293b", zerolinecolor: "#334155", ...(layout.xaxis || {}) },
      yaxis: { gridcolor: "#1e293b", zerolinecolor: "#334155", ...(layout.yaxis || {}) },
      legend: { orientation: "h", y: -0.22, ...(layout.legend || {}) },
      height,
      ...layout,
    };

    Plotly.newPlot(el, data || [], mergedLayout, {
      responsive: true,
      displayModeBar: false,
    });

    const handleResize = () => Plotly.Plots.resize(el);
    window.addEventListener("resize", handleResize);
    return () => {
      window.removeEventListener("resize", handleResize);
      Plotly.purge(el);
    };
  }, [data, layout, height]);

  return <div ref={containerRef} className="w-full" style={{ minHeight: height }} />;
}
