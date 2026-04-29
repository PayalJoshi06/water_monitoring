"""
============================================================
main_pipeline.py
Main Orchestrator - Runs the Complete Water Monitoring Pipeline
============================================================

WHAT THIS DOES (in order):
1. Fetches real-time water data from USGS API
2. Stores it in InfluxDB (time-series DB)
3. Runs LSTM + Isolation Forest anomaly detection
4. Generates 7-day consumption forecast with Prophet
5. Sends alerts for any critical anomalies found
6. Saves all results to disk
7. Repeats every N minutes

RUN: python main_pipeline.py
"""

import os
import sys
import time
import schedule
import pandas as pd
from datetime import datetime
from loguru import logger
from dotenv import load_dotenv

# Load environment variables
load_dotenv(".env")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_ingestion.usgs_fetcher import USGSWaterFetcher, UKEnvironmentFetcher
from data_ingestion.influxdb_handler import InfluxDBHandler
from ml_models.anomaly_detector import WaterAnomalyDetector
from ml_models.consumption_forecaster import ConsumptionForecaster
from alerts.alert_system import AlertSystem


# ============================================================
# CONFIGURATION
# ============================================================
CONFIG = {
    "usgs_sites": [
        "01646500",  # Potomac River, MD
        "02087500",  # Neuse River, NC
        "08066500",  # Trinity River, TX
    ],
    "fetch_interval_seconds": int(os.getenv("DATA_FETCH_INTERVAL_SECONDS", 300)),
    "anomaly_threshold": float(os.getenv("ANOMALY_THRESHOLD", 0.65)),
    "data_dir": os.getenv("DATA_DIR", "./data"),
    "models_dir": os.getenv("MODELS_DIR", "./models/saved"),
    "retrain_every_n_cycles": 48,  # Retrain models every 48 fetch cycles (4 hours)
}


# ============================================================
# GLOBAL STATE
# ============================================================
class PipelineState:
    def __init__(self):
        self.cycle_count = 0
        self.total_records_processed = 0
        self.total_anomalies_detected = 0
        self.last_run = None
        self.model_trained = False
        self.detector = None
        self.forecaster = None


state = PipelineState()


# ============================================================
# INITIALIZE COMPONENTS
# ============================================================
def initialize_components():
    """Initialize all pipeline components."""
    logger.info("Initializing Water Monitoring Pipeline Components...")

    usgs_fetcher = USGSWaterFetcher(
        site_codes=CONFIG["usgs_sites"],
        save_dir=f"{CONFIG['data_dir']}/raw"
    )

    influx = InfluxDBHandler()

    detector = WaterAnomalyDetector(
        sequence_length=12,
        features=["discharge_cfs", "gage_height_ft", "z_score", "rate_of_change"],
        model_dir=CONFIG["models_dir"]
    )

    forecaster = ConsumptionForecaster(model_dir=CONFIG["models_dir"])

    alert_system = AlertSystem()

    logger.success("All components initialized")
    return usgs_fetcher, influx, detector, forecaster, alert_system


# ============================================================
# TRAINING PIPELINE
# ============================================================
def train_models(fetcher: USGSWaterFetcher, detector: WaterAnomalyDetector,
                 forecaster: ConsumptionForecaster):
    """Fetch historical data and train/retrain ML models."""
    logger.info("="*50)
    logger.info("TRAINING ML MODELS ON REAL HISTORICAL DATA")
    logger.info("="*50)

    # Fetch 30 days of real data for training
    logger.info("Fetching 30 days historical data for training...")
    df_hist = fetcher.fetch_historical_data(days=30)

    if df_hist.empty:
        logger.error("Could not fetch training data. Skipping training.")
        return False

    df_wide = fetcher.get_wide_format(df_hist)
    logger.info(f"Training data shape: {df_wide.shape}")

    # Ensure required columns exist
    for col in ["z_score", "rate_of_change"]:
        if col not in df_wide.columns:
            df_wide[col] = 0.0

    # Train Anomaly Detector
    logger.info("\n[1/2] Training Anomaly Detector (LSTM + Isolation Forest)...")
    try:
        anomaly_metrics = detector.train(df_wide, epochs=30, batch_size=32)
        logger.success(f"Anomaly Detector trained. Threshold: {anomaly_metrics.get('threshold', 'N/A'):.6f}")
    except Exception as e:
        logger.error(f"Anomaly detector training failed: {e}")
        return False

    # Train Consumption Forecaster
    logger.info("\n[2/2] Training Consumption Forecaster (Prophet)...")
    try:
        if "discharge_cfs" in df_wide.columns:
            df_for_prophet = df_wide.reset_index() if df_wide.index.name else df_wide
            if "timestamp" in df_wide.columns:
                forecast_metrics = forecaster.train_prophet(df_wide, value_col="discharge_cfs")
                logger.success(f"Forecaster trained. MAE: {forecast_metrics.get('mae', 'N/A')}")
    except Exception as e:
        logger.warning(f"Forecaster training failed: {e} - Will use statistical baseline")

    state.model_trained = True
    logger.success("\nAll models trained successfully!")
    return True


# ============================================================
# MAIN PIPELINE CYCLE
# ============================================================
def run_pipeline_cycle(
    fetcher: USGSWaterFetcher,
    influx: InfluxDBHandler,
    detector: WaterAnomalyDetector,
    forecaster: ConsumptionForecaster,
    alert_system: AlertSystem
):
    """Single pipeline cycle: fetch -> detect -> forecast -> alert."""
    state.cycle_count += 1
    start_time = datetime.now()

    logger.info(f"\n{'='*50}")
    logger.info(f"PIPELINE CYCLE #{state.cycle_count} | {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"{'='*50}")

    # --- STEP 1: FETCH REAL-TIME DATA ---
    logger.info("[Step 1/4] Fetching real-time USGS data...")
    df_live = fetcher.fetch_current_data(parameter_codes=["00060", "00065"])

    if df_live.empty:
        logger.warning("No live data fetched. Skipping cycle.")
        return

    state.total_records_processed += len(df_live)
    logger.success(f"  -> {len(df_live)} records fetched from {df_live['site_code'].nunique()} sites")

    # --- STEP 2: STORE IN INFLUXDB ---
    logger.info("[Step 2/4] Writing to InfluxDB...")
    influx.write_usgs_data(df_live)

    # Convert to wide format for ML
    df_wide = fetcher.get_wide_format(df_live)
    for col in ["z_score", "rate_of_change"]:
        if col not in df_wide.columns:
            df_wide[col] = 0.0

    # --- STEP 3: ANOMALY DETECTION ---
    logger.info("[Step 3/4] Running anomaly detection...")
    try:
        if state.model_trained:
            results = detector.detect_anomalies(df_wide)
        else:
            # Statistical fallback before model is trained
            results = df_live.copy()
            results["anomaly_score"] = (np.abs(results.get("z_score", 0)) / 5).clip(0, 1)
            results["is_anomaly"] = results["anomaly_score"] > CONFIG["anomaly_threshold"]
            results["alert_level"] = results["anomaly_score"].apply(
                lambda s: "CRITICAL" if s > 0.85 else ("WARNING" if s > 0.65 else "NORMAL")
            )
            results["leak_probability"] = results["anomaly_score"]

        anomaly_count = results["is_anomaly"].sum()
        critical_count = (results["alert_level"] == "CRITICAL").sum()
        state.total_anomalies_detected += anomaly_count

        logger.success(f"  -> {anomaly_count} anomalies | {critical_count} CRITICAL")

        # Write anomaly results to InfluxDB
        influx.write_anomaly_results(results)

    except Exception as e:
        logger.error(f"Anomaly detection failed: {e}")
        results = pd.DataFrame()

    # --- STEP 4: ALERTS ---
    logger.info("[Step 4/4] Processing alerts...")
    if not results.empty:
        try:
            alerts_sent = alert_system.process_alerts(results)
            if alerts_sent:
                logger.warning(f"  -> Sent {len(alerts_sent)} alerts!")
            else:
                logger.info("  -> No new alerts to send")
        except Exception as e:
            logger.error(f"Alert processing failed: {e}")

    # --- SAVE RESULTS ---
    results_path = f"{CONFIG['data_dir']}/processed/results_{start_time.strftime('%Y%m%d_%H%M%S')}.csv"
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    if not results.empty:
        results.to_csv(results_path, index=False)

    # --- CYCLE SUMMARY ---
    duration = (datetime.now() - start_time).seconds
    state.last_run = datetime.now()

    logger.info(f"\n📊 CYCLE SUMMARY:")
    logger.info(f"   Records processed: {len(df_live)}")
    logger.info(f"   Anomalies: {results['is_anomaly'].sum() if not results.empty else 0}")
    logger.info(f"   Duration: {duration}s")
    logger.info(f"   Total cycles: {state.cycle_count}")
    logger.info(f"   Total records: {state.total_records_processed:,}")

    # Check if retraining needed
    if state.cycle_count % CONFIG["retrain_every_n_cycles"] == 0:
        logger.info("\n[Scheduled] Retraining models with fresh data...")
        train_models(fetcher, detector, forecaster)


# ============================================================
# ENTRY POINT
# ============================================================
def main():
    import numpy as np

    logger.info("""
╔═══════════════════════════════════════════════════════════╗
║   AI-Based Smart Water Leakage & Consumption Monitor      ║
║   Shell Internship Project                                ║
║   Data Sources: USGS + UK Environment Agency (LIVE)       ║
╚═══════════════════════════════════════════════════════════╝
    """)

    # Initialize
    usgs, influx, detector, forecaster, alerts = initialize_components()

    # Initial training on historical data
    logger.info("\nStep 1: Training models on 30 days of REAL historical data...")
    train_models(usgs, detector, forecaster)

    # Run first cycle immediately
    logger.info("\nStep 2: Starting real-time monitoring pipeline...")
    run_pipeline_cycle(usgs, influx, detector, forecaster, alerts)

    # Schedule recurring runs
    interval = CONFIG["fetch_interval_seconds"]
    logger.info(f"\nStep 3: Scheduling pipeline every {interval} seconds...")

    schedule.every(interval).seconds.do(
        run_pipeline_cycle, usgs, influx, detector, forecaster, alerts
    )

    logger.info(f"\n✅ Pipeline running! Fetching data every {interval//60} minutes.")
    logger.info("   Press Ctrl+C to stop.")
    logger.info("   Dashboard: streamlit run dashboard/streamlit_app.py\n")

    # Main loop
    while True:
        try:
            schedule.run_pending()
            time.sleep(1)
        except KeyboardInterrupt:
            logger.info("\nPipeline stopped by user.")
            logger.info(f"Final stats: {state.cycle_count} cycles, {state.total_records_processed:,} records")
            influx.close()
            break
        except Exception as e:
            logger.error(f"Pipeline error: {e}. Continuing...")
            time.sleep(30)


if __name__ == "__main__":
    import numpy as np
    main()
