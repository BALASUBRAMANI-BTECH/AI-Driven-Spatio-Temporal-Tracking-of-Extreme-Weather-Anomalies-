# AI-Driven Spatio-Temporal Tracking of Extreme Weather Anomalies in Medium-Range Forecasts

## Module 1: Weather Data Collection

Module 1 provides a production-ready Python pipeline for collecting, validating, cleaning, and persisting **medium-range forecast** and **historical** weather datasets across configurable geographical locations.

### Key Capabilities

- **Open-Meteo Forecast API** integration (up to 7+ days of hourly & daily parameters).
- **Open-Meteo Historical Archive API** integration (strictly separated from forecast data).
- **Optional ECMWF / ERA5 NetCDF** ingestion and NetCDF export via `xarray` + `netCDF4`.
- **9 Required Weather Parameters**:
  1. `temperature_2m` (°C)
  2. `temperature_2m_max` (°C)
  3. `temperature_2m_min` (°C)
  4. `relative_humidity_2m` (%)
  5. `precipitation` (mm)
  6. `wind_speed_10m` (km/h)
  7. `wind_direction_10m` (°)
  8. `surface_pressure` (hPa)
  9. `cloud_cover` (%)
- **Pre-configured Locations**: Chennai, Coimbatore, Madurai, Bengaluru, Mumbai, and Delhi (customizable via `config/locations.json`).
- **Data Cleaning & Validation**: UTC timestamp normalization, physical bounds validation, missing-value imputation, deduplication, and collection timestamp tracking.
- **Dashboard Preview**: CLI summary report + lightweight static `data/processed/status_preview.html`.

### Setup

```bash
cd weather_anomaly_project
pip install -r requirements.txt
```

Optionally copy `.env.example` to `.env` to override defaults (no API key is required for Open-Meteo open access).

### Running Module 1

```bash
python main.py
```

Optional flags:

```bash
python main.py --forecast-days 7 --historical-start 2026-11-01 --historical-end 2026-11-30
python main.py --era5-netcdf path/to/era5_data.nc
```

### Running Tests

```bash
pytest -v
```
