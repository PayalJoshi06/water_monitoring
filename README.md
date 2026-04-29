# 💧 AI-Based Smart Water Leakage & Consumption Monitoring System
### Shell Internship Level Project | 100% Software-Based | 100% Real Data

---

## 🏗️ Project Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     REAL DATA SOURCES                           │
│  USGS Water API (Free) │ UK Environment Agency │ OpenWeatherMap │
└──────────────────────────────┬──────────────────────────────────┘
                               ↓
┌─────────────────────────────────────────────────────────────────┐
│                  DATA INGESTION LAYER (Python)                  │
│         Fetch → Parse → Clean → Engineer Features              │
└──────────────────────────────┬──────────────────────────────────┘
                               ↓
┌─────────────────────────────────────────────────────────────────┐
│                 InfluxDB (Time-Series Database)                 │
│          Stores all sensor readings + anomaly results           │
└──────────────────────────────┬──────────────────────────────────┘
                               ↓
┌─────────────────────────────────────────────────────────────────┐
│                     AI / ML ENGINE                              │
│  LSTM Autoencoder │ Isolation Forest │ Prophet │ SHAP           │
└──────────┬────────────────────────────────────┬────────────────┘
           ↓                                    ↓
┌──────────────────────┐           ┌────────────────────────────┐
│ Streamlit Dashboard  │           │  Alert System              │
│ (Real-time UI)       │           │  Email + SMS (Twilio)      │
└──────────────────────┘           └────────────────────────────┘
           ↓
┌──────────────────────┐
│   Grafana Dashboards │
│   (Professional viz) │
└──────────────────────┘
```

---

## 📂 Project Structure

```
water_monitoring/
├── data_ingestion/
│   ├── usgs_fetcher.py          # USGS + UK Environment Agency APIs
│   └── influxdb_handler.py      # InfluxDB read/write operations
├── ml_models/
│   ├── anomaly_detector.py      # LSTM Autoencoder + Isolation Forest
│   ├── consumption_forecaster.py # Prophet + LSTM time-series forecast
│   └── digital_twin.py          # EPANET water network simulation
├── dashboard/
│   ├── streamlit_app.py         # Real-time Streamlit dashboard
│   └── grafana_dashboard.json   # Grafana dashboard config (import this)
├── alerts/
│   └── alert_system.py          # Email + SMS alert system
├── data/
│   ├── raw/                     # Raw API data (auto-saved)
│   └── processed/               # Anomaly detection results (auto-saved)
├── models/
│   └── saved/                   # Trained ML model files
├── main_pipeline.py             # Master orchestrator
├── requirements.txt             # Python dependencies
├── docker-compose.yml           # InfluxDB + Grafana + MLflow
└── .env.example                 # Configuration template
```

---

## 🔗 REAL DATA SOURCES (All Free, No Hardware)

| Source | URL | What You Get | API Key? |
|--------|-----|-------------|---------|
| **USGS Water Services** | https://waterservices.usgs.gov/nwis/iv/ | Real-time stream flow, water level, temperature | ❌ None needed |
| **UK Environment Agency** | https://environment.data.gov.uk/flood-monitoring | Live river levels, flood alerts, rainfall | ❌ None needed |
| **BATADAL Dataset** | https://www.batadal.net/data.html | Real water network attack/leak data | ❌ None needed |
| **LeakDB** | https://github.com/KIOS-Research/LeakDB | Benchmark pipe leakage dataset | ❌ None needed |
| **OpenWeatherMap** | https://openweathermap.org/api | Real-time weather (affects water usage) | ✅ Free tier |
| **Water Quality Portal** | https://www.waterqualitydata.us/webservices_documentation/ | US water quality measurements | ❌ None needed |

### Direct Download Links for Offline Datasets:
- **BATADAL**: https://www.batadal.net/data.html → Download `BATADAL_dataset03.csv`
- **LeakDB**: https://github.com/KIOS-Research/LeakDB/tree/main/Datasets
- **UCI Water**: https://archive.ics.uci.edu/dataset/375/water+treatment+plant

---

## 🚀 COMPLETE SETUP GUIDE (Step by Step)

### STEP 1: Clone & Setup Python Environment

```bash
# Create project directory
mkdir water_monitoring
cd water_monitoring

# Create virtual environment (ALWAYS use venv)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# Upgrade pip
pip install --upgrade pip

# Install all dependencies
pip install -r requirements.txt
```

### STEP 2: Configure Environment Variables

```bash
# Copy example env file
cp .env.example .env

# Edit .env file - REQUIRED settings:
# - OPENWEATHER_API_KEY (get free at openweathermap.org)
# - INFLUXDB_TOKEN (set after Step 3)
# All others are optional (email/SMS alerts)
```

### STEP 3: Start Infrastructure (Docker)

```bash
# Start InfluxDB + Grafana + MLflow
docker-compose up -d

# Verify all containers running
docker-compose ps

# Expected output:
# water_influxdb    running   0.0.0.0:8086->8086/tcp
# water_grafana     running   0.0.0.0:3000->3000/tcp
# water_mlflow      running   0.0.0.0:5000->5000/tcp
```

**Access URLs after startup:**
- InfluxDB UI: http://localhost:8086 (admin / watermonitor123)
- Grafana: http://localhost:3000 (admin / admin123)
- MLflow: http://localhost:5000

**Get InfluxDB Token:**
1. Open http://localhost:8086
2. Login as admin / watermonitor123
3. Go to Data → API Tokens → Generate All Access Token
4. Copy token to `.env` file as `INFLUXDB_TOKEN`

### STEP 4: Test Data Fetchers (Verify Real Data Works)

```bash
# Test USGS real-time data fetch (No API key needed)
python data_ingestion/usgs_fetcher.py

# You should see output like:
# [OK] Got 192 records from USGS
# timestamp           site_name              parameter_name  value
# 2024-01-15 08:00   Potomac River at...    discharge_cfs   1250.5
```

### STEP 5: Train ML Models on Real Historical Data

```bash
# Train all ML models (fetches 30 days of real USGS data)
python ml_models/anomaly_detector.py

# Expected output:
# [1] Fetching 30 days of real USGS data...
# [2] Training LSTM Autoencoder (50 epochs)...
#     Epoch 1/50 - loss: 0.0234 - val_loss: 0.0198
#     ...
# [3] Training Isolation Forest...
# [DONE] Models saved to ./models/saved/
```

```bash
# Train consumption forecaster
python ml_models/consumption_forecaster.py

# Expected output:
# [2] Training Prophet forecaster...
# [3] 7-day forecast generated
```

### STEP 6: Start Main Pipeline

```bash
# Start the full real-time pipeline
python main_pipeline.py

# Output:
# ╔══════════════════════════════╗
# ║  AI Water Monitoring System  ║
# ╚══════════════════════════════╝
# Fetching real data... 192 records
# Running anomaly detection... 3 anomalies
# Pipeline running every 5 minutes
```

### STEP 7: Start Dashboard

```bash
# In a NEW terminal window (keep pipeline running)
cd water_monitoring
source venv/bin/activate

# Launch Streamlit dashboard
streamlit run dashboard/streamlit_app.py

# Dashboard opens at: http://localhost:8501
```

### STEP 8: Setup Grafana Dashboard

1. Open http://localhost:3000 → Login (admin / admin123)
2. Go to **Connections → Data Sources → Add InfluxDB**
3. Set URL: `http://influxdb:8086` (within Docker network)
4. Auth Token: paste from `.env` file
5. Default Bucket: `water_data` → Save & Test
6. Go to **Dashboards → Import → Upload JSON**
7. Upload `dashboard/grafana_dashboard.json`

### STEP 9: Import BATADAL Dataset (for Leak Training)

```bash
# Download the BATADAL dataset (real water attack/leak data)
# URL: https://www.batadal.net/data.html

# Place downloaded file in:
cp ~/Downloads/BATADAL_dataset03.csv ./data/raw/

# Run training with BATADAL data
python -c "
import pandas as pd
from ml_models.anomaly_detector import WaterAnomalyDetector

df = pd.read_csv('./data/raw/BATADAL_dataset03.csv', parse_dates=['DATETIME'])
df.rename(columns={'DATETIME': 'timestamp'}, inplace=True)
print('BATADAL data loaded:', df.shape)
print(df.head())
"
```

---

## 🧪 Testing Each Component

```bash
# Test 1: Verify USGS data (real-time, no API key)
python -c "
from data_ingestion.usgs_fetcher import USGSWaterFetcher
f = USGSWaterFetcher(site_codes=['01646500'])
df = f.fetch_current_data()
print('USGS Test: OK -', len(df), 'records')
print(df[['timestamp','site_name','value']].tail(3).to_string())
"

# Test 2: Verify UK data
python -c "
from data_ingestion.usgs_fetcher import UKEnvironmentFetcher
f = UKEnvironmentFetcher()
df = f.fetch_all_stations()
print('UK Test: OK -', len(df), 'stations')
"

# Test 3: Verify anomaly detection
python -c "
from ml_models.anomaly_detector import WaterAnomalyDetector
import numpy as np, pandas as pd

d = WaterAnomalyDetector()
# Create test data
df = pd.DataFrame({
    'discharge_cfs': np.random.normal(500, 50, 100),
    'gage_height_ft': np.random.normal(10, 1, 100),
    'z_score': np.random.normal(0, 1, 100),
    'rate_of_change': np.random.normal(0, 5, 100)
})
# Inject anomaly
df.loc[90:95, 'discharge_cfs'] = 900
df.loc[90:95, 'z_score'] = 4.5

d.train(df, epochs=5)
results = d.detect_anomalies(df)
print('Anomaly Test: OK -', results['is_anomaly'].sum(), 'detected')
"

# Test 4: Dashboard (opens in browser)
streamlit run dashboard/streamlit_app.py
```

---

## 📊 MLflow Experiment Tracking

Open http://localhost:5000 after training to see:
- All training runs with hyperparameters
- Model performance metrics (MAE, RMSE, threshold)
- Model artifacts and files
- Comparison between runs

---

## 🔧 Troubleshooting

**"No module named X"**
```bash
pip install -r requirements.txt --upgrade
```

**"USGS API returns empty"**
```bash
# Check internet connection and try smaller site list
python -c "import requests; r = requests.get('https://waterservices.usgs.gov/nwis/iv/?sites=01646500&parameterCd=00060&format=json&period=P1D'); print(r.status_code)"
```

**"InfluxDB connection refused"**
```bash
docker-compose ps  # Check if containers running
docker-compose restart influxdb
```

**"TensorFlow not found"**
```bash
pip install tensorflow==2.15.0
# On Mac M1/M2:
pip install tensorflow-metal
```

**"Prophet installation fails"**
```bash
pip install pystan==3.4.0
pip install prophet
```

---

## 🎯 Project Demo Script (For Presentation)

```python
# demo.py - Run this to show all features in sequence
from data_ingestion.usgs_fetcher import USGSWaterFetcher
from ml_models.anomaly_detector import WaterAnomalyDetector

print("=== LIVE DEMO: AI Water Monitoring ===")
print()
print("[1] Fetching REAL data from USGS government API...")
f = USGSWaterFetcher(site_codes=["01646500"])
df = f.fetch_current_data()
print(f"    -> Got {len(df)} real readings from Potomac River, MD")
print(f"    -> Current flow: {df['value'].iloc[-1]:.1f} ft³/s")

print("\n[2] Running AI anomaly detection...")
# ... rest of demo
```

---

## 📈 Expected Results

When running correctly, you should see:
- **Real-time data** updating every 5 minutes from USGS
- **Dashboard** showing live charts at http://localhost:8501
- **Anomaly scores** between 0-1 for each reading
- **CRITICAL alerts** when anomaly score > 0.85
- **7-day forecast** with confidence intervals
- **MLflow** tracking all model experiments

---

## 🏆 What Makes This Shell-Level Quality

1. **Real government data** (USGS, UK Environment Agency) — not CSV files
2. **Production ML stack** (MLflow, InfluxDB, Grafana) used in industry
3. **EPANET Digital Twin** — same software used by utility engineers at Shell
4. **Explainable AI** (SHAP values) — required for engineering decisions
5. **Multi-model ensemble** — more robust than single model
6. **Full MLOps pipeline** — automated retraining, monitoring, alerting
7. **Dockerized infrastructure** — production-ready deployment
