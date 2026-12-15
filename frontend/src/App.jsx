import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { AuthProvider } from "./hooks/useAuth";
import ProtectedRoute from "./components/ProtectedRoute";
import DashboardLayout from "./layouts/DashboardLayout";
import LoginPage from "./pages/LoginPage";
import OverviewPage from "./pages/OverviewPage";
import WeatherMapPage from "./pages/WeatherMapPage";
import AnomalyDetectionPage from "./pages/AnomalyDetectionPage";
import TrackingPage from "./pages/TrackingPage";
import ForecastPage from "./pages/ForecastPage";
import RiskAssessmentPage from "./pages/RiskAssessmentPage";
import AlertsPage from "./pages/AlertsPage";
import AnalyticsPage from "./pages/AnalyticsPage";

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <Routes>
          <Route path="/login" element={<LoginPage />} />
          <Route
            path="/"
            element={
              <ProtectedRoute>
                <DashboardLayout />
              </ProtectedRoute>
            }
          >
            <Route index element={<OverviewPage />} />
            <Route path="map" element={<WeatherMapPage />} />
            <Route path="anomalies" element={<AnomalyDetectionPage />} />
            <Route path="tracking" element={<TrackingPage />} />
            <Route path="forecast" element={<ForecastPage />} />
            <Route path="risk" element={<RiskAssessmentPage />} />
            <Route path="alerts" element={<AlertsPage />} />
            <Route path="analytics" element={<AnalyticsPage />} />
          </Route>
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  );
}
