# HPC and AI for Log Analysis and Anomaly Detection (Near Real-Time Demo)

A minimal but serious end-to-end pipeline for ingesting, processing, and detecting anomalies in log streams in near real-time. The system uses Isolation Forest for anomaly detection, processes logs in 1-second windows, and provides a live Streamlit dashboard that updates every second.

## What This Project Does

This project demonstrates a complete log analysis pipeline that:
- **Ingests** large log streams efficiently using async processing
- **Processes** logs in 1-second windows and extracts numeric features
- **Detects** anomalies using Isolation Forest machine learning model
- **Monitors** results in real-time via a Streamlit dashboard
- **Evaluates** detection performance using ground-truth anomaly injections
- **Measures** end-to-end latency and reports percentiles (P50/P95/P99)
- **Stress tests** the system at different load levels to measure degradation

## Architecture

```
┌─────────────┐
│   Log       │
│  Generator  │──┐
│ (Synthetic) │  │
└─────────────┘  │
                 │
┌─────────────┐  │    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   Stream    │──┼───▶│   Parser     │───▶│   Features   │───▶│   Model      │
│  (Async)    │  │    │              │    │  Extraction  │    │ (Isolation   │
└─────────────┘  │    └──────────────┘    └──────────────┘    │   Forest)    │
                 │                                              └──────────────┘
                 │                                                      │
                 │                                                      ▼
                 │                                              ┌──────────────┐
                 │                                              │   Metrics    │
                 │                                              │    Store     │
                 │                                              │   (JSON)     │
                 │                                              └──────────────┘
                 │                                                      │
                 │                                                      ▼
                 │                                              ┌──────────────┐
                 │                                              │  Dashboard    │
                 │                                              │  (Streamlit)  │
                 │                                              └──────────────┘
                 │
                 └─── Ground Truth Labels (for evaluation)
```

### Data Flow

1. **Generator** creates synthetic logs (normal patterns + injected anomalies) with ground truth labels
2. **Stream** provides async interface for log ingestion with rate limiting
3. **Parser** converts raw log lines to structured dictionaries
4. **Features** aggregates logs into 1-second windows and extracts 7 numeric features:
   - `log_count`: Number of logs in window
   - `error_rate`: Proportion of ERROR/CRITICAL logs
   - `unique_ips`: Number of unique IP addresses
   - `unique_users`: Number of unique users
   - `status_4xx_rate`: Proportion of 4xx HTTP status codes
   - `status_5xx_rate`: Proportion of 5xx HTTP status codes
   - `avg_response_time`: Average response time in milliseconds
5. **Model** (Isolation Forest) scores each window for anomalies
6. **Metrics** calculates precision/recall/F1 and latency percentiles
7. **Dashboard** reads from shared JSON store and displays real-time metrics

### Ground Truth

A 1-second window is marked as anomalous if anomaly injection is active during that window. The generator injects anomalies after a configurable delay (default: 30 seconds) for a configurable duration (default: 5 seconds).

## Setup

### Prerequisites

- Python 3.11 or higher
- pip (Python package manager)

### Installation

1. **Navigate to the project directory:**
   ```bash
   cd project_demo
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment:**
   - On Windows:
     ```bash
     venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Step 1: Train the Model

First, train the Isolation Forest model on normal log data:

```bash
python scripts/train_model.py
```

This will:
- Generate 60 seconds of normal log data
- Extract features from 1-second windows
- Train the Isolation Forest model
- Save the model to `outputs/model.pkl`

**Options:**
- `--config config.yaml`: Specify config file (default: `config.yaml`)
- `--duration 60`: Training duration in seconds (default: 60)

### Step 2: Start the Dashboard

In one terminal, start the Streamlit dashboard:

```bash
streamlit run src/monitoring/dashboard.py
```

The dashboard will open in your browser (usually at `http://localhost:8501`). It auto-refreshes every second to show real-time metrics.

### Step 3: Run the Live Demo

In another terminal, start the live pipeline:

```bash
python scripts/run_live_demo.py
```

This will:
- Start generating logs continuously
- Process logs in 1-second windows
- Detect anomalies using the trained model
- Update the metrics store (`outputs/metrics.json`) every second
- Inject anomalies after 30 seconds (configurable) for 5 seconds

**Options:**
- `--config config.yaml`: Specify config file (default: `config.yaml`)

Watch the dashboard to see:
- Logs per second
- Anomalies detected per second
- Recent anomalies table
- Precision/Recall/F1 metrics
- Latency percentiles (P50/P95/P99)

Press `Ctrl+C` to stop the pipeline.

### Step 4: Run Stress Tests (Optional)

Test the system at different load levels:

```bash
python scripts/run_stress_test.py
```

This will:
- Test at load levels: 1k/s, 5k/s, 10k/s (best-effort based on machine capacity)
- Measure throughput, dropped logs, and latency at each level
- Generate a report to `outputs/stress_report.json`
- Print a summary table

**Options:**
- `--config config.yaml`: Specify config file (default: `config.yaml`)
- `--output outputs/stress_report.json`: Output report file

## Configuration

Edit `config.yaml` to customize behavior:

```yaml
generator:
  base_rate: 100              # Normal logs per second
  anomaly_injection_after: 30 # Seconds before first anomaly injection
  anomaly_duration: 5         # Duration of anomaly injection

processing:
  window_size: 1              # Window size in seconds
  batch_size: 100             # Logs per batch

model:
  contamination: 0.1          # Expected anomaly rate (Isolation Forest)
  n_estimators: 100           # Number of trees
  baseline_threshold: 0.3     # Error rate threshold for baseline comparison

dashboard:
  refresh_interval: 1         # Dashboard refresh interval (seconds)
  metrics_file: outputs/metrics.json

stress_test:
  load_levels: [1000, 5000, 10000]  # Load levels to test (best-effort)
  duration_per_level: 30            # Test duration per level (seconds)
```

## Interpreting the Dashboard

### Main Metrics

- **Logs/sec**: Current log ingestion rate
- **Anomalies/sec**: Current anomaly detection rate
- **Anomalies (last 60s)**: Total anomalies detected in the last 60 seconds
- **F1-Score**: Harmonic mean of precision and recall (higher is better)

### Detection Performance

- **Precision**: Proportion of detected anomalies that are true anomalies
- **Recall**: Proportion of true anomalies that were detected
- **F1-Score**: Balanced metric combining precision and recall
- **Accuracy**: Overall classification accuracy

### Latency Percentiles

- **P50**: Median latency (50% of requests faster)
- **P95**: 95th percentile latency (95% of requests faster)
- **P99**: 99th percentile latency (99% of requests faster)
- **Mean**: Average latency

### Recent Anomalies Table

Shows the last 20 detected anomalies with:
- Timestamp
- Anomaly score (lower = more anomalous)
- Log count in window
- Error rate
- Unique IPs and users

## Interpreting Reports

### Metrics Report (`outputs/metrics.json`)

The live metrics file contains:
- Real-time performance metrics
- Detection performance (precision/recall/F1)
- Latency statistics
- Recent anomalies list

### Stress Test Report (`outputs/stress_report.json`)

Contains:
- Test results for each load level
- Throughput measurements
- Dropped log counts
- Latency percentiles at each load level

Use this to understand system degradation under load.

## Project Structure

```
project_demo/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── config.yaml              # Configuration file
├── src/
│   ├── ingestion/
│   │   ├── generator.py     # Synthetic log generator with anomaly injection
│   │   └── stream.py        # Async streaming interface
│   ├── processing/
│   │   ├── parser.py        # Log parser
│   │   └── features.py      # Feature extraction from windows
│   ├── detection/
│   │   └── model.py         # Isolation Forest wrapper
│   ├── evaluation/
│   │   ├── metrics.py       # Precision/recall/F1 calculation
│   │   ├── latency.py       # Latency tracking and percentiles
│   │   ├── stress.py       # Stress testing
│   │   └── report.py        # Report generation
│   ├── monitoring/
│   │   └── dashboard.py     # Streamlit dashboard
│   └── app.py               # Main pipeline orchestrator
├── scripts/
│   ├── train_model.py      # Train Isolation Forest model
│   ├── run_live_demo.py    # Run live pipeline
│   └── run_stress_test.py  # Run stress tests
├── data/                    # Sample data (optional)
└── outputs/                 # Model and reports
    ├── model.pkl           # Trained model
    ├── metrics.json        # Live metrics (updated every second)
    └── stress_report.json  # Stress test results
```

## Example Commands

```bash
# Train model
python scripts/train_model.py --duration 60

# Start dashboard (in one terminal)
streamlit run src/monitoring/dashboard.py

# Run live demo (in another terminal)
python scripts/run_live_demo.py

# Run stress test
python scripts/run_stress_test.py --output outputs/stress_report.json
```

## Sample Output

### Training
```
Loading config from config.yaml...
Generating 60 seconds of normal log data...
Collected 60 training windows
Training data shape: (60, 7)
Training Isolation Forest model...
Model trained and saved to outputs/model.pkl
Model parameters: contamination=0.1, n_estimators=100
```

### Live Demo
```
============================================================
Live Demo - Log Analysis and Anomaly Detection
============================================================

Pipeline is running. Press Ctrl+C to stop.

To view the dashboard, run in another terminal:
  streamlit run src/monitoring/dashboard.py

============================================================

Starting pipeline...
Metrics will be written to: outputs/metrics.json
```

### Stress Test
```
============================================================
Stress Test Summary
============================================================
Load (logs/s)    Throughput      Dropped    P50 (ms)     P95 (ms)     P99 (ms)
------------------------------------------------------------
1000            998.5           0          12.34        45.67        89.12
5000            4876.2          23         15.23        78.45        156.78
10000           8234.1          1765       28.90        145.67       298.34
============================================================
```

## Future Work

This is a minimal demo. Potential enhancements:

1. **Distributed Processing**: Use Kafka for log ingestion, Spark for processing
2. **Advanced Models**: Autoencoders, LSTM, or ensemble methods
3. **Real-time Streaming**: Kafka Streams or Flink for true real-time processing
4. **Kubernetes Deployment**: Containerize and deploy to Kubernetes
5. **Multiple Data Sources**: Support multiple log formats and sources
6. **Alerting**: Integrate with alerting systems (PagerDuty, Slack)
7. **Historical Analysis**: Store results in time-series database (InfluxDB, TimescaleDB)
8. **Feature Engineering**: More sophisticated features (time-based, frequency-based)
9. **Model Retraining**: Automatic model retraining on new data
10. **Multi-tenancy**: Support multiple applications/environments

## Troubleshooting

### Model Not Found Error
```
ERROR: Model must be trained first. Run train_model.py
```
**Solution**: Run `python scripts/train_model.py` first.

### Dashboard Shows "Waiting for metrics data"
**Solution**: Make sure `python scripts/run_live_demo.py` is running in another terminal.

### Low Throughput in Stress Tests
**Solution**: This is expected - stress tests are best-effort based on machine capacity. The system measures degradation, not guarantees maximum throughput.

### JSON Decode Errors in Dashboard
**Solution**: The dashboard has retry logic for atomic writes. If errors persist, check that the metrics file is being written correctly.

## License

This is a demonstration project for educational purposes.
