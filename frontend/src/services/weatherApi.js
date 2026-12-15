import apiClient from "./apiClient";

export const authApi = {
  login: async (username, password) => {
    const { data } = await apiClient.post("/auth/login", { username, password });
    return data;
  },
  me: async () => {
    const { data } = await apiClient.get("/auth/me");
    return data;
  },
  logout: async () => {
    const { data } = await apiClient.post("/auth/logout");
    return data;
  },
};

export const dashboardApi = {
  getHealth: async () => (await apiClient.get("/health")).data,
  getSummary: async () => (await apiClient.get("/dashboard/summary")).data,
  syncPipeline: async () => (await apiClient.post("/pipeline/sync")).data,
};

export const weatherApi = {
  getLocations: async () => (await apiClient.get("/weather/locations")).data,
  getLatest: async (params = {}) =>
    (await apiClient.get("/weather/latest", { params })).data,
};

export const anomaliesApi = {
  list: async (params = {}) =>
    (await apiClient.get("/anomalies", { params })).data,
  summary: async () => (await apiClient.get("/anomalies/summary")).data,
};

export const trackingApi = {
  list: async (params = {}) =>
    (await apiClient.get("/tracking", { params })).data,
  getTrack: async (trackId) =>
    (await apiClient.get(`/tracking/${encodeURIComponent(trackId)}`)).data,
};

export const forecastApi = {
  list: async (params = {}) =>
    (await apiClient.get("/forecast", { params })).data,
  summary: async () => (await apiClient.get("/forecast/summary")).data,
};

export const riskApi = {
  getSummary: async () => (await apiClient.get("/risk/summary")).data,
  getAssessments: async (params = {}) =>
    (await apiClient.get("/risk/assessments", { params })).data,
  getLocationRisk: async (location) =>
    (await apiClient.get(`/risk/location/${encodeURIComponent(location)}`)).data,
};

export const alertsApi = {
  list: async (params = {}) => (await apiClient.get("/alerts", { params })).data,
  listActive: async () => (await apiClient.get("/alerts/active")).data,
  getById: async (alertId) =>
    (await apiClient.get(`/alerts/${encodeURIComponent(alertId)}`)).data,
  generate: async (payload = { min_alert_score: 20.0, dataset_filter: "forecast" }) =>
    (await apiClient.post("/alerts/generate", payload)).data,
  updateStatus: async (alertId, payload) =>
    (
      await apiClient.patch(
        `/alerts/${encodeURIComponent(alertId)}/status`,
        payload
      )
    ).data,
};
