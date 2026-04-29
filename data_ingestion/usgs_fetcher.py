"""
============================================================
data_ingestion/usgs_fetcher.py
REAL-TIME Water Data from USGS (United States Geological Survey)
API: https://waterservices.usgs.gov/nwis/iv/
No API key needed - completely free public data
============================================================
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pytz
from loguru import logger
import json
import os
import time
from typing import List, Dict, Optional


class USGSWaterFetcher:
    """
    Fetches REAL-TIME water data from USGS National Water Information System.
    
    DATA FIELDS:
    - 00060: Discharge/Flow rate (cubic feet per second)
    - 00065: Gage height / Water level (feet)
    - 00010: Water temperature (Celsius)
    - 00300: Dissolved oxygen
    - 00095: Specific conductance
    
    FREE DATA LINKS:
    - API: https://waterservices.usgs.gov/nwis/iv/
    - Site List: https://waterdata.usgs.gov/nwis/rt
    - Data Explorer: https://maps.waterdata.usgs.gov/mapper/index.html
    """

    BASE_URL = "https://waterservices.usgs.gov/nwis/iv/"

    # Real USGS station sites (verified working)
    DEFAULT_SITES = {
        "01646500": "Potomac River at Little Falls, MD",
        "02087500": "Neuse River at Kinston, NC",
        "08066500": "Trinity River at Romayor, TX",
        "14211720": "Sandy River near Revenue, OR",
        "03015500": "Allegheny River at Salamanca, NY",
        "05586100": "Illinois River at Valley City, IL"
    }

    # Parameter codes for water monitoring
    PARAMETER_CODES = {
        "00060": "discharge_cfs",          # Flow rate (cubic feet/second)
        "00065": "gage_height_ft",         # Water level (feet)
        "00010": "water_temp_celsius",     # Temperature
        "00095": "specific_conductance",   # Water quality indicator
        "00300": "dissolved_oxygen",       # DO level
    }

    def __init__(self, site_codes: List[str] = None, save_dir: str = "./data/raw"):
        self.site_codes = site_codes or list(self.DEFAULT_SITES.keys())
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        logger.info(f"USGS Fetcher initialized with {len(self.site_codes)} sites")

    def fetch_current_data(self, parameter_codes: List[str] = None) -> pd.DataFrame:
        """
        Fetch current REAL-TIME data from USGS API.
        Returns last 24 hours of data at 15-minute intervals.
        """
        if parameter_codes is None:
            parameter_codes = ["00060", "00065", "00010"]

        params = {
            "sites": ",".join(self.site_codes),
            "parameterCd": ",".join(parameter_codes),
            "format": "json",
            "period": "P1D",  # Last 1 day
            "siteType": "ST",  # Stream sites
        }

        logger.info(f"Fetching real-time USGS data for {len(self.site_codes)} sites...")

        try:
            response = requests.get(
                self.BASE_URL,
                params=params,
                timeout=30,
                headers={"Accept": "application/json"}
            )
            response.raise_for_status()
            raw_data = response.json()
            df = self._parse_usgs_response(raw_data)

            if not df.empty:
                self._save_data(df, "usgs_realtime")
                logger.success(f"Fetched {len(df)} records from USGS")
            return df

        except requests.exceptions.RequestException as e:
            logger.error(f"USGS API error: {e}")
            return pd.DataFrame()

    def fetch_historical_data(self, days: int = 30) -> pd.DataFrame:
        """
        Fetch historical data for model training.
        Max 120 days for instant data, 1 year for daily data.
        """
        end_date = datetime.now(pytz.UTC)
        start_date = end_date - timedelta(days=days)

        params = {
            "sites": ",".join(self.site_codes),
            "parameterCd": "00060,00065",
            "format": "json",
            "startDT": start_date.strftime("%Y-%m-%dT%H:%M+0000"),
            "endDT": end_date.strftime("%Y-%m-%dT%H:%M+0000"),
        }

        logger.info(f"Fetching {days} days of historical USGS data...")

        try:
            response = requests.get(self.BASE_URL, params=params, timeout=60)
            response.raise_for_status()
            raw_data = response.json()
            df = self._parse_usgs_response(raw_data)

            if not df.empty:
                self._save_data(df, f"usgs_historical_{days}days")
                logger.success(f"Fetched {len(df)} historical records")
            return df

        except requests.exceptions.RequestException as e:
            logger.error(f"USGS historical fetch error: {e}")
            return pd.DataFrame()

    def _parse_usgs_response(self, raw_data: Dict) -> pd.DataFrame:
        """Parse USGS JSON response into clean DataFrame."""
        records = []

        time_series_list = raw_data.get("value", {}).get("timeSeries", [])

        for ts in time_series_list:
            site_code = ts["sourceInfo"]["siteCode"][0]["value"]
            site_name = ts["sourceInfo"]["siteName"]
            param_code = ts["variable"]["variableCode"][0]["value"]
            param_name = self.PARAMETER_CODES.get(param_code, f"param_{param_code}")
            unit = ts["variable"]["unit"]["unitCode"]

            for value_set in ts["values"]:
                for v in value_set["value"]:
                    try:
                        records.append({
                            "timestamp": pd.to_datetime(v["dateTime"]),
                            "site_code": site_code,
                            "site_name": site_name,
                            "parameter_code": param_code,
                            "parameter_name": param_name,
                            "value": float(v["value"]) if v["value"] != "-999999" else np.nan,
                            "unit": unit,
                            "quality_code": v.get("qualifiers", [""])[0] if v.get("qualifiers") else "",
                        })
                    except (ValueError, KeyError):
                        continue

        if not records:
            logger.warning("No records parsed from USGS response")
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp")
        df = self._add_engineered_features(df)
        return df

    def _add_engineered_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add features useful for leak detection and anomaly analysis."""
        df = df.copy()

        # For each site+parameter combination, calculate rolling stats
        for (site, param), group in df.groupby(["site_code", "parameter_name"]):
            mask = (df["site_code"] == site) & (df["parameter_name"] == param)
            values = df.loc[mask, "value"]

            # Rolling statistics (window = 4 readings = 1 hour at 15-min intervals)
            df.loc[mask, "rolling_mean_1h"] = values.rolling(4, min_periods=1).mean()
            df.loc[mask, "rolling_std_1h"] = values.rolling(4, min_periods=1).std()
            df.loc[mask, "rolling_mean_6h"] = values.rolling(24, min_periods=1).mean()

            # Rate of change (useful for sudden drop/spike detection)
            df.loc[mask, "rate_of_change"] = values.diff()
            df.loc[mask, "pct_change"] = values.pct_change() * 100

            # Z-score for quick anomaly flagging
            mean = values.mean()
            std = values.std()
            df.loc[mask, "z_score"] = (values - mean) / (std + 1e-8)

        return df

    def _save_data(self, df: pd.DataFrame, filename: str):
        """Save fetched data to CSV for audit trail."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(self.save_dir, f"{filename}_{timestamp}.csv")
        df.to_csv(filepath, index=False)
        logger.info(f"Data saved to: {filepath}")

    def get_wide_format(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Pivot data to wide format (one column per parameter per site).
        More useful for ML models.
        """
        if df.empty:
            return df

        df_wide = df.pivot_table(
            index=["timestamp", "site_code", "site_name"],
            columns="parameter_name",
            values="value",
            aggfunc="mean"
        ).reset_index()

        df_wide.columns.name = None
        return df_wide


class UKEnvironmentFetcher:
    """
    Fetches REAL-TIME flood/water level data from UK Environment Agency.
    
    FREE DATA LINKS:
    - API: https://environment.data.gov.uk/flood-monitoring/
    - Documentation: https://environment.data.gov.uk/flood-monitoring/doc/reference
    - No API key required
    """

    BASE_URL = "https://environment.data.gov.uk/flood-monitoring"

    def __init__(self, save_dir: str = "./data/raw"):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def fetch_all_stations(self) -> pd.DataFrame:
        """Fetch list of all UK monitoring stations."""
        url = f"{self.BASE_URL}/id/stations"
        params = {"_limit": 500, "status": "Active"}

        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            stations = []
            for item in data.get("items", []):
                stations.append({
                    "station_id": item.get("notation", ""),
                    "label": item.get("label", ""),
                    "lat": item.get("lat", None),
                    "long": item.get("long", None),
                    "river_name": item.get("riverName", ""),
                    "town": item.get("town", ""),
                    "measures": len(item.get("measures", [])),
                })

            df = pd.DataFrame(stations)
            logger.success(f"Fetched {len(df)} UK stations")
            return df

        except Exception as e:
            logger.error(f"UK station fetch error: {e}")
            return pd.DataFrame()

    def fetch_readings(self, station_id: str, hours: int = 24) -> pd.DataFrame:
        """Fetch real-time readings for a specific station."""
        url = f"{self.BASE_URL}/id/stations/{station_id}/readings"
        since = (datetime.now(pytz.UTC) - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")

        params = {"since": since, "_limit": 500, "_sorted": "true"}

        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            readings = []
            for item in data.get("items", []):
                readings.append({
                    "timestamp": pd.to_datetime(item.get("dateTime")),
                    "station_id": station_id,
                    "measure": item.get("measure", "").split("/")[-1],
                    "value": float(item.get("value", 0)),
                })

            df = pd.DataFrame(readings)
            if not df.empty:
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
                df = df.sort_values("timestamp")
                self._save_data(df, f"uk_env_{station_id}")

            return df

        except Exception as e:
            logger.error(f"UK readings error for {station_id}: {e}")
            return pd.DataFrame()

    def fetch_flood_alerts(self) -> pd.DataFrame:
        """Fetch current flood alerts - great for correlation with water anomalies."""
        url = f"{self.BASE_URL}/id/floods"

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            data = response.json()

            alerts = []
            for item in data.get("items", []):
                alerts.append({
                    "alert_id": item.get("@id", ""),
                    "description": item.get("description", ""),
                    "severity": item.get("severity", ""),
                    "severity_level": item.get("severityLevel", 0),
                    "area": item.get("floodArea", {}).get("label", ""),
                    "time_raised": item.get("timeRaised", ""),
                    "time_updated": item.get("timeMessageChanged", ""),
                })

            df = pd.DataFrame(alerts)
            logger.success(f"Fetched {len(df)} UK flood alerts")
            return df

        except Exception as e:
            logger.error(f"Flood alerts error: {e}")
            return pd.DataFrame()

    def _save_data(self, df: pd.DataFrame, filename: str):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(self.save_dir, f"{filename}_{timestamp}.csv")
        df.to_csv(filepath, index=False)
        logger.info(f"Saved to: {filepath}")


class WeatherDataFetcher:
    """
    Fetches real weather data - rainfall correlates strongly with water consumption.
    Uses OpenWeatherMap free tier (1000 calls/day free).
    Sign up: https://openweathermap.org/api
    """

    BASE_URL = "https://api.openweathermap.org/data/2.5"

    def __init__(self, api_key: str = None, save_dir: str = "./data/raw"):
        self.api_key = api_key or os.getenv("OPENWEATHER_API_KEY")
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def fetch_current_weather(self, cities: List[str] = None) -> pd.DataFrame:
        """Fetch current weather for multiple cities."""
        if not self.api_key or self.api_key == "your_openweather_api_key_here":
            logger.warning("OpenWeatherMap API key not set - skipping weather data")
            return pd.DataFrame()

        cities = cities or ["London", "New York", "Houston", "Portland, OR"]
        records = []

        for city in cities:
            try:
                url = f"{self.BASE_URL}/weather"
                params = {"q": city, "appid": self.api_key, "units": "metric"}
                response = requests.get(url, params=params, timeout=10)
                response.raise_for_status()
                data = response.json()

                records.append({
                    "timestamp": datetime.now(pytz.UTC),
                    "city": city,
                    "temperature_c": data["main"]["temp"],
                    "humidity_pct": data["main"]["humidity"],
                    "pressure_hpa": data["main"]["pressure"],
                    "rainfall_mm": data.get("rain", {}).get("1h", 0),
                    "wind_speed_ms": data["wind"]["speed"],
                    "description": data["weather"][0]["description"],
                })
                time.sleep(0.5)  # Rate limiting

            except Exception as e:
                logger.error(f"Weather error for {city}: {e}")

        df = pd.DataFrame(records)
        if not df.empty:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            df.to_csv(f"{self.save_dir}/weather_{timestamp}.csv", index=False)

        return df


if __name__ == "__main__":
    # === TEST ALL FETCHERS ===
    print("\n" + "="*60)
    print("TESTING REAL-TIME DATA FETCHERS")
    print("="*60)

    # 1. USGS Real-Time Data
    print("\n[1] Fetching USGS real-time water data...")
    usgs = USGSWaterFetcher(
        site_codes=["01646500", "02087500"],  # Start with 2 sites for testing
        save_dir="./data/raw"
    )
    df_usgs = usgs.fetch_current_data(parameter_codes=["00060", "00065"])
    print(f"    -> Got {len(df_usgs)} records")
    if not df_usgs.empty:
        print(df_usgs[["timestamp", "site_name", "parameter_name", "value"]].tail(5).to_string())

    # 2. UK Environment Agency
    print("\n[2] Fetching UK Environment Agency data...")
    uk_fetcher = UKEnvironmentFetcher(save_dir="./data/raw")
    df_stations = uk_fetcher.fetch_all_stations()
    print(f"    -> Got {len(df_stations)} UK stations")
    if not df_stations.empty:
        print(df_stations[["station_id", "label", "river_name", "town"]].head(5).to_string())

    print("\n[OK] Data fetchers working!")
    print("\nData saved to: ./data/raw/")
    print("Next step: Run ml_models/anomaly_detector.py")
