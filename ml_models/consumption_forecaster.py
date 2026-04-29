"""
============================================================
ml_models/consumption_forecaster.py
Water Consumption Forecasting
Uses: Facebook Prophet + LSTM for short/long-term forecasting
============================================================
"""

import pandas as pd
import numpy as np
import os
import json
import joblib
from datetime import datetime, timedelta
from loguru import logger
from typing import Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

try:
    from prophet import Prophet
    from prophet.diagnostics import cross_validation, performance_metrics
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False
    logger.warning("Prophet not installed. Run: pip install prophet")

try:
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    import tensorflow as tf
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False


class ConsumptionForecaster:
    """
    Dual-model water consumption forecaster.
    
    - Prophet: Best for daily/weekly seasonal patterns (long-term)
    - LSTM: Best for short-term hourly predictions
    
    Outputs:
    - 24-hour ahead forecast
    - 7-day forecast
    - Consumption anomaly flags (unexpected spikes)
    - Trend analysis
    """

    def __init__(self, model_dir: str = "./models/saved"):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.prophet_model = None
        self.lstm_model = None
        self.scaler = None
        self.sequence_length = 24

    # =========================================================
    # PROPHET FORECASTING (Long-term: days/weeks)
    # =========================================================

    def train_prophet(self, df: pd.DataFrame, value_col: str = "discharge_cfs") -> Dict:
        """
        Train Prophet model on water consumption time series.
        
        Prophet handles:
        - Daily seasonality (morning peak, evening peak)
        - Weekly patterns (weekend vs weekday)
        - Holiday effects
        - Long-term trends
        """
        if not PROPHET_AVAILABLE:
            logger.error("Prophet not available. Install with: pip install prophet")
            return {}

        # Prophet requires 'ds' (datetime) and 'y' (value) columns
        prophet_df = pd.DataFrame({
            "ds": pd.to_datetime(df.index if df.index.name == "timestamp" else df.get("timestamp", pd.RangeIndex(len(df)))),
            "y": df[value_col].fillna(method="ffill").fillna(0)
        })

        # Remove timezone for Prophet compatibility
        if hasattr(prophet_df["ds"].dtype, "tz") and prophet_df["ds"].dt.tz is not None:
            prophet_df["ds"] = prophet_df["ds"].dt.tz_localize(None)

        prophet_df = prophet_df.dropna()

        logger.info(f"Training Prophet on {len(prophet_df)} observations...")

        self.prophet_model = Prophet(
            seasonality_mode="multiplicative",   # Better for water consumption
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=True,
            changepoint_prior_scale=0.05,        # Sensitivity to trend changes
            seasonality_prior_scale=10,
            interval_width=0.95,                 # 95% confidence intervals
            mcmc_samples=0                       # Faster MAP estimation
        )

        # Add custom regressors if weather data available
        # self.prophet_model.add_regressor('temperature')
        # self.prophet_model.add_regressor('rainfall')

        self.prophet_model.fit(prophet_df)

        # Cross-validation
        metrics = {}
        try:
            df_cv = cross_validation(
                self.prophet_model,
                initial="15 days",
                period="7 days",
                horizon="3 days"
            )
            perf = performance_metrics(df_cv)
            metrics = {
                "mae": float(perf["mae"].mean()),
                "rmse": float(perf["rmse"].mean()),
                "mape": float(perf["mape"].mean()),
                "horizon_days": 3
            }
            logger.success(f"Prophet CV - MAE: {metrics['mae']:.3f}, RMSE: {metrics['rmse']:.3f}")
        except Exception as e:
            logger.warning(f"Cross-validation skipped: {e}")

        # Save model
        prophet_path = os.path.join(self.model_dir, "prophet_model.json")
        with open(prophet_path, "w") as f:
            from prophet.serialize import model_to_json
            json.dump(model_to_json(self.prophet_model), f)

        logger.success("Prophet model trained and saved")
        return metrics

    def forecast_prophet(self, days_ahead: int = 7) -> pd.DataFrame:
        """Generate future consumption forecast using Prophet."""
        if self.prophet_model is None:
            logger.error("Prophet model not trained")
            return pd.DataFrame()

        future = self.prophet_model.make_future_dataframe(
            periods=days_ahead * 24,  # Hourly predictions
            freq="H"
        )

        forecast = self.prophet_model.predict(future)

        # Extract relevant columns
        result = forecast[[
            "ds", "yhat", "yhat_lower", "yhat_upper",
            "trend", "weekly", "daily"
        ]].tail(days_ahead * 24).copy()

        result.rename(columns={
            "ds": "timestamp",
            "yhat": "forecast_value",
            "yhat_lower": "forecast_lower_95",
            "yhat_upper": "forecast_upper_95"
        }, inplace=True)

        result["forecast_horizon_hours"] = range(1, len(result) + 1)

        logger.success(f"Generated {len(result)}-step Prophet forecast")
        return result

    # =========================================================
    # LSTM FORECASTING (Short-term: next 24 hours)
    # =========================================================

    def build_lstm_forecaster(self, n_features: int = 1) -> object:
        """Build LSTM model for short-term consumption prediction."""
        if not TF_AVAILABLE:
            return None

        model = Sequential([
            LSTM(128, activation='tanh', return_sequences=True,
                 input_shape=(self.sequence_length, n_features)),
            Dropout(0.2),
            LSTM(64, activation='tanh', return_sequences=True),
            Dropout(0.2),
            LSTM(32, activation='tanh', return_sequences=False),
            Dense(16, activation='relu'),
            Dense(1)  # Predict next value
        ])

        model.compile(optimizer='adam', loss='huber', metrics=['mae'])
        logger.info(f"LSTM Forecaster: {model.count_params():,} parameters")
        return model

    def train_lstm(
        self,
        df: pd.DataFrame,
        value_col: str = "discharge_cfs",
        epochs: int = 50,
        batch_size: int = 32
    ) -> Dict:
        """Train LSTM for next-step consumption prediction."""
        if not TF_AVAILABLE:
            logger.warning("TensorFlow not available - skipping LSTM forecaster")
            return {}

        from sklearn.preprocessing import MinMaxScaler
        self.scaler = MinMaxScaler()

        values = df[value_col].fillna(method="ffill").fillna(0).values.reshape(-1, 1)
        scaled = self.scaler.fit_transform(values)

        # Create sequences
        X, y = [], []
        for i in range(self.sequence_length, len(scaled)):
            X.append(scaled[i - self.sequence_length:i])
            y.append(scaled[i])

        X, y = np.array(X), np.array(y)

        # Train/val split (80/20 chronological)
        split = int(len(X) * 0.8)
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]

        self.lstm_model = self.build_lstm_forecaster(n_features=1)

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
        ]

        logger.info(f"Training LSTM Forecaster on {len(X_train)} samples...")
        history = self.lstm_model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        # Evaluate
        val_pred = self.lstm_model.predict(X_val, verbose=0)
        val_pred_inv = self.scaler.inverse_transform(val_pred)
        y_val_inv = self.scaler.inverse_transform(y_val)

        mae = np.mean(np.abs(val_pred_inv - y_val_inv))
        rmse = np.sqrt(np.mean((val_pred_inv - y_val_inv) ** 2))

        metrics = {
            "mae": float(mae),
            "rmse": float(rmse),
            "epochs_trained": len(history.history["loss"])
        }

        # Save
        self.lstm_model.save(os.path.join(self.model_dir, "lstm_forecaster.h5"))
        joblib.dump(self.scaler, os.path.join(self.model_dir, "forecast_scaler.joblib"))

        logger.success(f"LSTM Forecaster - MAE: {mae:.3f}, RMSE: {rmse:.3f}")
        return metrics

    def forecast_lstm(self, df: pd.DataFrame, value_col: str = "discharge_cfs", steps_ahead: int = 24) -> pd.DataFrame:
        """Generate multi-step ahead forecast using LSTM."""
        if self.lstm_model is None or self.scaler is None:
            logger.error("LSTM model not trained")
            return pd.DataFrame()

        values = df[value_col].fillna(method="ffill").fillna(0).values
        scaled = self.scaler.transform(values.reshape(-1, 1))

        # Use last sequence_length values as seed
        current_sequence = scaled[-self.sequence_length:].reshape(1, self.sequence_length, 1)

        predictions = []
        for step in range(steps_ahead):
            next_val = self.lstm_model.predict(current_sequence, verbose=0)[0, 0]
            predictions.append(next_val)

            # Slide window
            current_sequence = np.roll(current_sequence, -1, axis=1)
            current_sequence[0, -1, 0] = next_val

        # Inverse transform
        predictions_inv = self.scaler.inverse_transform(
            np.array(predictions).reshape(-1, 1)
        ).flatten()

        # Build result DataFrame
        last_timestamp = pd.to_datetime(df["timestamp"].iloc[-1]) if "timestamp" in df.columns else datetime.now()
        timestamps = [last_timestamp + timedelta(hours=i + 1) for i in range(steps_ahead)]

        result = pd.DataFrame({
            "timestamp": timestamps,
            "lstm_forecast": predictions_inv,
            "step_ahead": range(1, steps_ahead + 1)
        })

        logger.success(f"Generated {steps_ahead}-step LSTM forecast")
        return result

    # =========================================================
    # CONSUMPTION ANOMALY DETECTION
    # =========================================================

    def detect_consumption_anomalies(
        self,
        actual: pd.DataFrame,
        forecast: pd.DataFrame,
        value_col: str = "discharge_cfs"
    ) -> pd.DataFrame:
        """
        Flag consumption anomalies by comparing actual vs forecast.
        
        Anomaly types:
        - SPIKE: Actual >> Forecast (possible main break / burst)
        - DROP: Actual << Forecast (possible leak upstream / meter failure)
        - SUSTAINED: Multiple hours outside confidence interval
        """
        if actual.empty or forecast.empty:
            return pd.DataFrame()

        # Merge actual with forecast
        merged = actual.merge(forecast, on="timestamp", how="inner")

        if "forecast_upper_95" in merged.columns:
            merged["above_upper"] = merged[value_col] > merged["forecast_upper_95"]
            merged["below_lower"] = merged[value_col] < merged["forecast_lower_95"]
            merged["deviation_pct"] = (
                (merged[value_col] - merged["forecast_value"]) / (merged["forecast_value"] + 1e-8)
            ) * 100

            def classify(row):
                if row["above_upper"] and row["deviation_pct"] > 25:
                    return "CONSUMPTION_SPIKE"
                elif row["below_lower"] and row["deviation_pct"] < -25:
                    return "CONSUMPTION_DROP"
                elif abs(row["deviation_pct"]) > 15:
                    return "CONSUMPTION_WARNING"
                else:
                    return "NORMAL"

            merged["consumption_anomaly_type"] = merged.apply(classify, axis=1)
            merged["consumption_anomaly"] = merged["consumption_anomaly_type"] != "NORMAL"

        return merged


if __name__ == "__main__":
    print("\n" + "="*60)
    print("TESTING CONSUMPTION FORECASTER")
    print("="*60)

    import sys
    sys.path.append("..")
    from data_ingestion.usgs_fetcher import USGSWaterFetcher

    # Fetch historical data
    print("\n[1] Fetching 30-day historical data...")
    fetcher = USGSWaterFetcher(site_codes=["01646500"])
    df = fetcher.fetch_historical_data(days=30)
    df_wide = fetcher.get_wide_format(df)
    print(f"   -> {len(df_wide)} records, columns: {df_wide.columns.tolist()}")

    # Initialize forecaster
    forecaster = ConsumptionForecaster(model_dir="./models/saved")

    # Train Prophet
    if "discharge_cfs" in df_wide.columns:
        print("\n[2] Training Prophet forecaster...")
        df_wide_reset = df_wide.reset_index() if df_wide.index.name else df_wide
        if "timestamp" in df_wide_reset.columns:
            df_wide_reset = df_wide_reset.set_index("timestamp")
        metrics = forecaster.train_prophet(df_wide_reset.reset_index(), value_col="discharge_cfs")
        print(f"   Metrics: {metrics}")

        print("\n[3] Generating 7-day forecast...")
        forecast_df = forecaster.forecast_prophet(days_ahead=7)
        print(f"   -> {len(forecast_df)} forecasted hours")
        print(forecast_df[["timestamp", "forecast_value", "forecast_lower_95", "forecast_upper_95"]].head(5).to_string())

    print("\n[DONE] Consumption Forecaster Ready!")
