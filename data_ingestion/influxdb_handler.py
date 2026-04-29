"""
============================================================
data_ingestion/influxdb_handler.py
InfluxDB Time-Series Database Handler
- Stores all real-time water sensor data
- Powers Grafana dashboards
- Free Cloud: https://cloud2.influxdata.com
============================================================
"""

import pandas as pd
from datetime import datetime
import pytz
from loguru import logger
import os
from typing import List, Dict, Optional

try:
    from influxdb_client import InfluxDBClient, Point, WritePrecision
    from influxdb_client.client.write_api import SYNCHRONOUS
    INFLUXDB_AVAILABLE = True
except ImportError:
    INFLUXDB_AVAILABLE = False
    logger.warning("influxdb-client not installed. Run: pip install influxdb-client")


class InfluxDBHandler:
    """
    Handles all InfluxDB operations for water monitoring data.
    
    Setup Instructions:
    1. Free cloud: https://cloud2.influxdata.com (sign up)
    2. OR local: docker run -p 8086:8086 influxdb:2.0
    3. Create bucket named 'water_data'
    4. Copy token to .env file
    """

    def __init__(self):
        self.url = os.getenv("INFLUXDB_URL", "http://localhost:8086")
        self.token = os.getenv("INFLUXDB_TOKEN", "")
        self.org = os.getenv("INFLUXDB_ORG", "water_monitoring_org")
        self.bucket = os.getenv("INFLUXDB_BUCKET", "water_data")
        self.client = None
        self.write_api = None
        self.query_api = None
        self._connect()

    def _connect(self):
        """Establish connection to InfluxDB."""
        if not INFLUXDB_AVAILABLE:
            logger.warning("InfluxDB client not available")
            return

        if not self.token or self.token == "your_influxdb_token_here":
            logger.warning("InfluxDB token not configured. Data will be saved to CSV only.")
            return

        try:
            self.client = InfluxDBClient(url=self.url, token=self.token, org=self.org)
            self.write_api = self.client.write_api(write_options=SYNCHRONOUS)
            self.query_api = self.client.query_api()
            logger.success(f"Connected to InfluxDB at {self.url}")
        except Exception as e:
            logger.error(f"InfluxDB connection failed: {e}")

    def write_usgs_data(self, df: pd.DataFrame):
        """Write USGS water data to InfluxDB."""
        if not self.write_api or df.empty:
            return

        points = []
        for _, row in df.iterrows():
            if pd.isna(row.get("value")):
                continue

            point = (
                Point("water_flow")
                .tag("site_code", str(row.get("site_code", "")))
                .tag("site_name", str(row.get("site_name", "")))
                .tag("parameter", str(row.get("parameter_name", "")))
                .tag("source", "usgs")
                .field("value", float(row["value"]))
                .field("z_score", float(row.get("z_score", 0)))
                .field("rate_of_change", float(row.get("rate_of_change", 0) or 0))
                .time(row["timestamp"], WritePrecision.SECONDS)
            )
            points.append(point)

        try:
            self.write_api.write(bucket=self.bucket, record=points)
            logger.success(f"Wrote {len(points)} USGS points to InfluxDB")
        except Exception as e:
            logger.error(f"InfluxDB write error: {e}")

    def write_anomaly_results(self, df: pd.DataFrame):
        """Write ML anomaly detection results to InfluxDB."""
        if not self.write_api or df.empty:
            return

        points = []
        for _, row in df.iterrows():
            point = (
                Point("anomaly_detection")
                .tag("site_code", str(row.get("site_code", "")))
                .tag("model", str(row.get("model", "ensemble")))
                .field("anomaly_score", float(row.get("anomaly_score", 0)))
                .field("is_anomaly", int(row.get("is_anomaly", 0)))
                .field("leak_probability", float(row.get("leak_probability", 0)))
                .field("consumption_forecast", float(row.get("forecast", 0)))
                .time(row.get("timestamp", datetime.now(pytz.UTC)), WritePrecision.SECONDS)
            )
            points.append(point)

        try:
            self.write_api.write(bucket=self.bucket, record=points)
            logger.success(f"Wrote {len(points)} anomaly results to InfluxDB")
        except Exception as e:
            logger.error(f"InfluxDB anomaly write error: {e}")

    def query_recent_data(self, hours: int = 24, parameter: str = "discharge_cfs") -> pd.DataFrame:
        """Query recent data from InfluxDB."""
        if not self.query_api:
            return pd.DataFrame()

        flux_query = f"""
        from(bucket: "{self.bucket}")
          |> range(start: -{hours}h)
          |> filter(fn: (r) => r._measurement == "water_flow")
          |> filter(fn: (r) => r.parameter == "{parameter}")
          |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
        """

        try:
            tables = self.query_api.query_data_frame(flux_query)
            if isinstance(tables, list):
                df = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
            else:
                df = tables
            logger.info(f"Queried {len(df)} records from InfluxDB")
            return df
        except Exception as e:
            logger.error(f"InfluxDB query error: {e}")
            return pd.DataFrame()

    def query_anomalies(self, hours: int = 24) -> pd.DataFrame:
        """Query detected anomalies from InfluxDB."""
        if not self.query_api:
            return pd.DataFrame()

        flux_query = f"""
        from(bucket: "{self.bucket}")
          |> range(start: -{hours}h)
          |> filter(fn: (r) => r._measurement == "anomaly_detection")
          |> filter(fn: (r) => r["is_anomaly"] == 1)
          |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
        """

        try:
            tables = self.query_api.query_data_frame(flux_query)
            if isinstance(tables, list):
                df = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
            else:
                df = tables
            return df
        except Exception as e:
            logger.error(f"InfluxDB anomaly query error: {e}")
            return pd.DataFrame()

    def close(self):
        """Close InfluxDB connection."""
        if self.client:
            self.client.close()
            logger.info("InfluxDB connection closed")
