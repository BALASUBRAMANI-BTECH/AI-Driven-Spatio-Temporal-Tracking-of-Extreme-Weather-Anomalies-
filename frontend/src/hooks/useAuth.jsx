import React, { createContext, useContext, useEffect, useState } from "react";
import { authApi } from "../services/weatherApi";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [token, setToken] = useState(() =>
    localStorage.getItem("weather_auth_token")
  );
  const [user, setUser] = useState(() => {
    const raw = localStorage.getItem("weather_auth_user");
    return raw ? JSON.parse(raw) : null;
  });
  const [loading, setLoading] = useState(Boolean(token && !user));

  useEffect(() => {
    if (token && !user) {
      authApi
        .me()
        .then((u) => {
          setUser(u);
          localStorage.setItem("weather_auth_user", JSON.stringify(u));
        })
        .catch(() => {
          localStorage.removeItem("weather_auth_token");
          localStorage.removeItem("weather_auth_user");
          setToken(null);
          setUser(null);
        })
        .finally(() => setLoading(false));
    } else {
      setLoading(false);
    }
  }, [token, user]);

  const login = async (username, password) => {
    const data = await authApi.login(username, password);
    localStorage.setItem("weather_auth_token", data.access_token);
    localStorage.setItem("weather_auth_user", JSON.stringify(data.user));
    setToken(data.access_token);
    setUser(data.user);
    return data.user;
  };

  const logout = async () => {
    try {
      await authApi.logout();
    } catch {
      // Stateless token clear even if backend call fails
    }
    localStorage.removeItem("weather_auth_token");
    localStorage.removeItem("weather_auth_user");
    setToken(null);
    setUser(null);
  };

  return (
    <AuthContext.Provider
      value={{ token, user, loading, isAuthenticated: Boolean(token), login, logout }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
