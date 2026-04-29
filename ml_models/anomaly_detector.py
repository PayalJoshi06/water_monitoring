"""
============================================================
ml_models/anomaly_detector.py
LSTM Autoencoder + Isolation Forest Ensemble
For Real-Time Water Leakage & Anomaly Detection
============================================================

HOW IT WORKS:
- LSTM Autoencoder: Learns "normal" water flow patterns
  When reconstruction error is HIGH -> anomaly detected
- Isolation Forest: Statistical anomaly detection
- Ensemble: Combines both for higher accuracy

INTERPRETATION:
- anomaly_score > 0.85 -> HIGH leak probability
- anomaly_score 0.65-0.85 -> MEDIUM suspicion
- anomaly_score < 0.65 -> Normal
"""

import numpy as np
import pandas as pd
import joblib
import os
import mlflow
import mlflow.keras
import shap
from datetime import datetime
from loguru import logger
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
from typing import Tuple, Optional, List, Dict
import warnings
warnings.filterwarnings('ignore')

try:
    import tensorflow as tf
    from tensorflow.keras.models import Model, Sequential, load_model
    from tensorflow.keras.layers import (
        LSTM, Dense, RepeatVector, TimeDistributed,
        Dropout, Input, BatchNormalization
    )
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    logger.warning("TensorFlow not installed. Only Isolation Forest will be used.")


class WaterAnomalyDetector:
    """
    Ensemble Anomaly Detection for Water Leakage.
    
    Models Used:
    1. LSTM Autoencoder - Deep learning temporal pattern analysis
    2. Isolation Forest - Statistical anomaly isolation
    3. Z-Score - Simple threshold-based detection
    
    Final score = weighted ensemble of all three
    """

    def __init__(
        self,
        sequence_length: int = 24,      # 24 time steps = 6 hours at 15-min intervals
        features: List[str] = None,
        model_dir: str = "./models/saved",
        mlflow_uri: str = "http://localhost:5000"
    ):
        self.sequence_length = sequence_length
        self.features = features or ["discharge_cfs", "gage_height_ft", "z_score", "rate_of_change"]
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)

        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.isolation_forest = None
        self.lstm_autoencoder = None
        self.threshold = None  # Reconstruction error threshold
        self.is_trained = False

        # MLflow tracking
        try:
            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment("water_anomaly_detection")
            self.mlflow_enabled = True
        except Exception:
            self.mlflow_enabled = False
            logger.info("MLflow not available - running without experiment tracking")

        logger.info(f"Anomaly Detector initialized (sequence_length={sequence_length})")

    # =========================================================
    # DATA PREPARATION
    # =========================================================

    def prepare_data(self, df: pd.DataFrame, feature_cols: List[str] = None) -> np.ndarray:
        """
        Prepare time-series data for LSTM Autoencoder.
        Creates overlapping sequences for temporal learning.
        
        Input: DataFrame with time-series columns
        Output: 3D array [samples, timesteps, features]
        """
        cols = feature_cols or self.features
        available_cols = [c for c in cols if c in df.columns]

        if not available_cols:
            logger.error(f"None of the required columns found. Available: {df.columns.tolist()}")
            raise ValueError("No feature columns available")

        logger.info(f"Using features: {available_cols}")

        # Handle NaN values
        data = df[available_cols].fillna(method="ffill").fillna(0).values

        # Normalize
        data_scaled = self.scaler.fit_transform(data)

        # Create sequences
        sequences = []
        for i in range(len(data_scaled) - self.sequence_length + 1):
            sequences.append(data_scaled[i:i + self.sequence_length])

        sequences = np.array(sequences)
        logger.info(f"Created {len(sequences)} sequences of shape {sequences.shape}")
        return sequences

    # =========================================================
    # LSTM AUTOENCODER
    # =========================================================

    def build_lstm_autoencoder(self, n_features: int) -> Model:
        """
        Build LSTM Autoencoder architecture.
        
        Architecture:
        Input -> LSTM Encoder (compress to latent space)
             -> RepeatVector (bottleneck)
             -> LSTM Decoder (reconstruct)
             -> Output
        
        High reconstruction error = anomalous pattern = potential leak
        """
        if not TF_AVAILABLE:
            logger.warning("TensorFlow not available - using only Isolation Forest")
            return None

        inputs = Input(shape=(self.sequence_length, n_features))

        # === ENCODER ===
        x = LSTM(128, activation='tanh', return_sequences=True)(inputs)
        x = BatchNormalization()(x)
        x = Dropout(0.2)(x)
        x = LSTM(64, activation='tanh', return_sequences=True)(x)
        x = Dropout(0.2)(x)
        encoded = LSTM(32, activation='tanh', return_sequences=False)(x)  # Bottleneck

        # === REPEAT VECTOR (bridge encoder to decoder) ===
        x = RepeatVector(self.sequence_length)(encoded)

        # === DECODER ===
        x = LSTM(32, activation='tanh', return_sequences=True)(x)
        x = Dropout(0.2)(x)
        x = LSTM(64, activation='tanh', return_sequences=True)(x)
        x = BatchNormalization()(x)
        x = LSTM(128, activation='tanh', return_sequences=True)(x)
        decoded = TimeDistributed(Dense(n_features))(x)

        model = Model(inputs, decoded)
        model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])

        logger.info(f"LSTM Autoencoder built: {model.count_params():,} parameters")
        return model

    def train(
        self,
        df: pd.DataFrame,
        epochs: int = 50,
        batch_size: int = 32,
        validation_split: float = 0.15
    ) -> Dict:
        """
        Train the anomaly detection ensemble on normal water flow data.
        
        IMPORTANT: Train on NORMAL data only (no leak periods).
        The model learns normal patterns - deviations = anomalies.
        
        Returns training metrics dict.
        """
        logger.info("="*50)
        logger.info("TRAINING WATER ANOMALY DETECTION MODEL")
        logger.info("="*50)

        # Prepare sequences
        feature_cols = [c for c in self.features if c in df.columns]
        sequences = self.prepare_data(df, feature_cols)
        n_features = sequences.shape[2]

        run_id = None

        if self.mlflow_enabled:
            mlflow.start_run(run_name=f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            mlflow.log_params({
                "sequence_length": self.sequence_length,
                "n_features": n_features,
                "epochs": epochs,
                "batch_size": batch_size,
                "features": str(feature_cols),
                "training_samples": len(sequences)
            })

        # === TRAIN LSTM AUTOENCODER ===
        history = None
        if TF_AVAILABLE:
            self.lstm_autoencoder = self.build_lstm_autoencoder(n_features)

            callbacks = [
                EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
                ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1),
                ModelCheckpoint(
                    filepath=os.path.join(self.model_dir, "lstm_autoencoder_best.h5"),
                    monitor='val_loss', save_best_only=True, verbose=1
                )
            ]

            logger.info("Training LSTM Autoencoder...")
            history = self.lstm_autoencoder.fit(
                sequences, sequences,  # Autoencoder: input = target
                epochs=epochs,
                batch_size=batch_size,
                validation_split=validation_split,
                callbacks=callbacks,
                verbose=1,
                shuffle=True
            )

            # Calculate reconstruction error threshold (95th percentile of training errors)
            reconstructed = self.lstm_autoencoder.predict(sequences, verbose=0)
            reconstruction_errors = np.mean(np.abs(sequences - reconstructed), axis=(1, 2))
            self.threshold = np.percentile(reconstruction_errors, 95)
            logger.success(f"Reconstruction error threshold: {self.threshold:.6f}")

        # === TRAIN ISOLATION FOREST ===
        logger.info("Training Isolation Forest...")
        flat_sequences = sequences.reshape(len(sequences), -1)
        self.isolation_forest = IsolationForest(
            n_estimators=200,
            contamination=0.05,  # Expect 5% anomalies
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
        self.isolation_forest.fit(flat_sequences)
        logger.success("Isolation Forest trained")

        # Save models
        self._save_models()
        self.is_trained = True

        metrics = {
            "threshold": float(self.threshold) if self.threshold else 0,
            "training_samples": len(sequences),
            "n_features": n_features,
            "epochs_trained": len(history.history["loss"]) if history else 0,
            "final_train_loss": float(history.history["loss"][-1]) if history else 0,
            "final_val_loss": float(history.history["val_loss"][-1]) if history else 0,
        }

        if self.mlflow_enabled:
            mlflow.log_metrics(metrics)
            mlflow.end_run()
            logger.success(f"Training metrics logged to MLflow")

        logger.success("Model training complete!")
        return metrics

    # =========================================================
    # DETECTION / INFERENCE
    # =========================================================

    def detect_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run anomaly detection on new data.
        
        Returns DataFrame with added columns:
        - anomaly_score: 0-1 (higher = more anomalous)
        - is_anomaly: boolean
        - leak_probability: 0-1
        - alert_level: NORMAL / WARNING / CRITICAL
        - detection_method: which model flagged it
        """
        if not self.is_trained:
            logger.warning("Model not trained. Loading saved models...")
            self._load_models()

        feature_cols = [c for c in self.features if c in df.columns]
        results = df.copy()

        # Initialize score columns
        results["lstm_score"] = 0.0
        results["iso_score"] = 0.0
        results["zscore_flag"] = 0

        # --- LSTM Autoencoder Score ---
        if TF_AVAILABLE and self.lstm_autoencoder is not None and self.threshold is not None:
            try:
                sequences = self.prepare_data(df, feature_cols)
                reconstructed = self.lstm_autoencoder.predict(sequences, verbose=0)
                errors = np.mean(np.abs(sequences - reconstructed), axis=(1, 2))

                # Normalize errors to 0-1 range using threshold
                lstm_scores = np.clip(errors / (self.threshold * 2), 0, 1)

                # Map scores back to original df rows
                # Each sequence covers sequence_length rows; score maps to last row
                for i, score in enumerate(lstm_scores):
                    row_idx = i + self.sequence_length - 1
                    if row_idx < len(results):
                        results.iloc[row_idx, results.columns.get_loc("lstm_score")] = score

            except Exception as e:
                logger.error(f"LSTM scoring error: {e}")

        # --- Isolation Forest Score ---
        if self.isolation_forest is not None:
            try:
                data = df[feature_cols].fillna(0).values
                data_scaled = self.scaler.transform(data)

                # Create flat sequences for isolation forest
                sequences_flat = np.array([
                    data_scaled[max(0, i-self.sequence_length+1):i+1].flatten()
                    for i in range(len(data_scaled))
                ])

                # Pad short sequences
                expected_size = self.sequence_length * len(feature_cols)
                if sequences_flat.shape[1] < expected_size:
                    pad_width = expected_size - sequences_flat.shape[1]
                    sequences_flat = np.pad(sequences_flat, ((0,0),(pad_width,0)))

                iso_scores_raw = -self.isolation_forest.score_samples(sequences_flat)
                iso_min, iso_max = iso_scores_raw.min(), iso_scores_raw.max()
                iso_normalized = (iso_scores_raw - iso_min) / (iso_max - iso_min + 1e-8)
                results["iso_score"] = iso_normalized

            except Exception as e:
                logger.error(f"Isolation Forest scoring error: {e}")

        # --- Z-Score Flagging ---
        if "z_score" in results.columns:
            results["zscore_flag"] = (np.abs(results["z_score"]) > 3).astype(float)

        # --- Ensemble Score (weighted combination) ---
        results["anomaly_score"] = (
            0.50 * results["lstm_score"] +
            0.35 * results["iso_score"] +
            0.15 * results["zscore_flag"]
        )

        # --- Classification ---
        results["is_anomaly"] = results["anomaly_score"] > float(os.getenv("ANOMALY_THRESHOLD", 0.65))
        results["leak_probability"] = results["anomaly_score"].clip(0, 1)

        # --- Alert Level ---
        def assign_alert(score):
            if score >= 0.85:
                return "CRITICAL"
            elif score >= 0.65:
                return "WARNING"
            else:
                return "NORMAL"

        results["alert_level"] = results["anomaly_score"].apply(assign_alert)

        # --- Detection Method ---
        def detection_method(row):
            methods = []
            if row["lstm_score"] > 0.65:
                methods.append("LSTM")
            if row["iso_score"] > 0.65:
                methods.append("IsolationForest")
            if row["zscore_flag"] > 0:
                methods.append("ZScore")
            return "+".join(methods) if methods else "None"

        results["detection_method"] = results.apply(detection_method, axis=1)

        anomaly_count = results["is_anomaly"].sum()
        critical_count = (results["alert_level"] == "CRITICAL").sum()
        logger.info(f"Detection complete: {anomaly_count} anomalies, {critical_count} CRITICAL alerts")

        return results

    def explain_anomaly(self, df: pd.DataFrame, n_samples: int = 100) -> pd.DataFrame:
        """
        Use SHAP to explain WHY an anomaly was detected.
        Shows which features contributed most to the anomaly score.
        
        Returns DataFrame with SHAP values per feature.
        """
        if self.isolation_forest is None:
            logger.warning("Model not trained - cannot compute SHAP values")
            return pd.DataFrame()

        feature_cols = [c for c in self.features if c in df.columns]
        data = df[feature_cols].fillna(0).values[:n_samples]

        try:
            explainer = shap.TreeExplainer(self.isolation_forest)
            shap_values = explainer.shap_values(data)

            shap_df = pd.DataFrame(
                shap_values,
                columns=[f"shap_{col}" for col in feature_cols]
            )
            shap_df["dominant_feature"] = shap_df.abs().idxmax(axis=1)
            shap_df["dominant_feature"] = shap_df["dominant_feature"].str.replace("shap_", "")

            logger.success("SHAP explainability computed successfully")
            return shap_df

        except Exception as e:
            logger.error(f"SHAP computation error: {e}")
            return pd.DataFrame()

    # =========================================================
    # SAVE & LOAD
    # =========================================================

    def _save_models(self):
        """Save all trained models to disk."""
        # Save Isolation Forest
        iso_path = os.path.join(self.model_dir, "isolation_forest.joblib")
        joblib.dump(self.isolation_forest, iso_path)

        # Save scaler
        scaler_path = os.path.join(self.model_dir, "scaler.joblib")
        joblib.dump(self.scaler, scaler_path)

        # Save LSTM
        if TF_AVAILABLE and self.lstm_autoencoder is not None:
            lstm_path = os.path.join(self.model_dir, "lstm_autoencoder.h5")
            self.lstm_autoencoder.save(lstm_path)

        # Save threshold
        import json
        config = {"threshold": self.threshold, "sequence_length": self.sequence_length, "features": self.features}
        config_path = os.path.join(self.model_dir, "model_config.json")
        with open(config_path, "w") as f:
            json.dump(config, f)

        logger.success(f"All models saved to {self.model_dir}")

    def _load_models(self):
        """Load saved models from disk."""
        import json

        config_path = os.path.join(self.model_dir, "model_config.json")
        if not os.path.exists(config_path):
            logger.warning("No saved models found. Please train first.")
            return

        with open(config_path) as f:
            config = json.load(f)
        self.threshold = config.get("threshold")
        self.sequence_length = config.get("sequence_length", self.sequence_length)
        self.features = config.get("features", self.features)

        iso_path = os.path.join(self.model_dir, "isolation_forest.joblib")
        if os.path.exists(iso_path):
            self.isolation_forest = joblib.load(iso_path)

        scaler_path = os.path.join(self.model_dir, "scaler.joblib")
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)

        if TF_AVAILABLE:
            lstm_path = os.path.join(self.model_dir, "lstm_autoencoder.h5")
            if os.path.exists(lstm_path):
                self.lstm_autoencoder = load_model(lstm_path)

        self.is_trained = True
        logger.success("Models loaded successfully")


if __name__ == "__main__":
    import sys
    sys.path.append("..")
    from data_ingestion.usgs_fetcher import USGSWaterFetcher

    print("\n" + "="*60)
    print("TRAINING WATER ANOMALY DETECTION MODEL")
    print("="*60)

    # Fetch real historical data for training
    print("\n[1] Fetching 30 days of real USGS data for training...")
    fetcher = USGSWaterFetcher(site_codes=["01646500", "02087500"])
    df_train = fetcher.fetch_historical_data(days=30)

    if df_train.empty:
        print("   No data fetched. Check internet connection.")
        exit(1)

    print(f"   -> Got {len(df_train)} records")

    # Pivot to wide format for ML
    df_wide = fetcher.get_wide_format(df_train)
    print(f"   -> Wide format: {df_wide.shape}")

    # Train model
    print("\n[2] Training anomaly detection models...")
    detector = WaterAnomalyDetector(
        sequence_length=12,
        model_dir="./models/saved"
    )

    # Add required features if missing
    for col in ["z_score", "rate_of_change"]:
        if col not in df_wide.columns:
            df_wide[col] = 0.0

    metrics = detector.train(df_wide, epochs=30, batch_size=16)
    print(f"\n[3] Training Results:")
    for k, v in metrics.items():
        print(f"   {k}: {v}")

    # Run detection on recent data
    print("\n[4] Running anomaly detection on recent data...")
    df_recent = fetcher.fetch_current_data(parameter_codes=["00060", "00065"])
    df_recent_wide = fetcher.get_wide_format(df_recent)
    for col in ["z_score", "rate_of_change"]:
        if col not in df_recent_wide.columns:
            df_recent_wide[col] = 0.0

    results = detector.detect_anomalies(df_recent_wide)
    anomalies = results[results["is_anomaly"] == True]

    print(f"\n   Anomalies detected: {len(anomalies)}")
    print(f"   CRITICAL alerts: {len(results[results['alert_level']=='CRITICAL'])}")
    print(f"\n   Sample results:")
    print(results[["anomaly_score", "alert_level", "detection_method"]].tail(10).to_string())

    print("\n[DONE] Anomaly Detection Model Ready!")
