"""
Main orchestrator for the log analysis pipeline.

Connects all components: generator → processing → detection → metrics store.
"""

import asyncio
import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import yaml

from .ingestion.generator import LogGenerator
from .ingestion.stream import LogStream
from .processing.parser import LogParser
from .processing.features import FeatureExtractor
from .detection.model import AnomalyDetector
from .evaluation.metrics import compute_window_metrics
from .evaluation.latency import LatencyTracker


class Pipeline:
    """Main pipeline orchestrator."""
    
    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize pipeline.
        
        Args:
            config_path: Path to config file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load components
        gen_config = self.config.get('generator', {})
        proc_config = self.config.get('processing', {})
        model_config = self.config.get('model', {})
        dashboard_config = self.config.get('dashboard', {})
        
        # Initialize components
        self.generator = LogGenerator(
            base_rate=gen_config.get('base_rate', 100),
            anomaly_injection_after=gen_config.get('anomaly_injection_after', 30),
            anomaly_duration=gen_config.get('anomaly_duration', 5)
        )
        self.stream = LogStream(self.generator)
        self.parser = LogParser()
        self.feature_extractor = FeatureExtractor(
            window_size=proc_config.get('window_size', 1)
        )
        self.metrics_window = proc_config.get('metrics_window', 100)  # Rolling window for metrics
        
        # Load model - resolve path relative to config file location
        model_path = 'outputs/model.pkl'
        if not Path(model_path).is_absolute():
            config_dir = Path(config_path).parent
            model_path = str(config_dir / model_path)
        
        try:
            self.detector = AnomalyDetector.load(model_path)
        except FileNotFoundError:
            raise FileNotFoundError("Model must be trained first. Run train_model.py")
        
        # Metrics store - resolve path relative to project root
        metrics_file = dashboard_config.get('metrics_file', 'outputs/metrics.json')
        if not Path(metrics_file).is_absolute():
            # Resolve relative to config file location (project root)
            config_dir = Path(config_path).parent
            self.metrics_file = str(config_dir / metrics_file)
        else:
            self.metrics_file = metrics_file
        Path(self.metrics_file).parent.mkdir(parents=True, exist_ok=True)
        
        # State
        self.window_results: List[Tuple[bool, int]] = []  # (ground_truth, prediction)
        self.recent_anomalies: List[Dict] = []
        self.latency_tracker = LatencyTracker()
        self.anomaly_count_last_60s = 0
        self.anomaly_timestamps: List[float] = []
    
    def _write_metrics_atomic(self, metrics: Dict):
        """
        Write metrics to JSON file atomically.
        
        Args:
            metrics: Dictionary with metrics
        """
        # Write to temp file first, then rename (atomic on most filesystems)
        temp_file = self.metrics_file + '.tmp'
        
        try:
            with open(temp_file, 'w') as f:
                json.dump(metrics, f, indent=2)
            
            # Atomic rename - use shutil.move for better Windows compatibility
            # If target exists and is locked, try direct write as fallback
            try:
                if Path(self.metrics_file).exists():
                    Path(self.metrics_file).unlink()
                shutil.move(temp_file, self.metrics_file)
            except (PermissionError, OSError):
                # Fallback: write directly (dashboard has retry logic for partial reads)
                with open(self.metrics_file, 'w') as f:
                    json.dump(metrics, f, indent=2)
                # Clean up temp file if it exists
                if Path(temp_file).exists():
                    try:
                        Path(temp_file).unlink()
                    except:
                        pass
        except Exception as e:
            # Last resort: write directly
            try:
                with open(self.metrics_file, 'w') as f:
                    json.dump(metrics, f, indent=2)
            except Exception as write_error:
                print(f"Warning: Could not write metrics: {write_error}")
    
    def _update_metrics(self):
        """Update metrics store with current state."""
        # Compute window metrics
        if self.window_results:
            # Use rolling window if configured (only last N windows)
            if self.metrics_window > 0 and len(self.window_results) > self.metrics_window:
                recent_results = self.window_results[-self.metrics_window:]
            else:
                recent_results = self.window_results
            
            # Count anomalies for metrics calculation
            true_anomalies = sum(1 for gt, _ in recent_results if gt)
            predicted_anomalies = sum(1 for _, pred in recent_results if pred == -1)
            
            window_metrics = compute_window_metrics(recent_results)
        else:
            window_metrics = {
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'accuracy': 0.0
            }
        
        # Get latency stats
        latency_stats = self.latency_tracker.get_stats()
        
        # Count anomalies in last 60 seconds
        current_time = time.time()
        self.anomaly_timestamps = [ts for ts in self.anomaly_timestamps 
                                   if current_time - ts <= 60]
        self.anomaly_count_last_60s = len(self.anomaly_timestamps)
        
        # Get stream stats
        stream_stats = self.stream.get_stats()
        
        # Count anomalies per second (from recent windows)
        anomalies_per_sec = 0
        if self.window_results:
            recent_anomalies = [pred == -1 for _, pred in self.window_results[-10:]]
            anomalies_per_sec = sum(recent_anomalies) / min(10, len(self.window_results))
        
        # Build metrics dictionary
        metrics = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'logs_per_sec': stream_stats.get('logs_per_sec', 0.0),
            'anomalies_per_sec': anomalies_per_sec,
            'anomalies_last_60s': self.anomaly_count_last_60s,
            'precision': window_metrics['precision'],
            'recall': window_metrics['recall'],
            'f1': window_metrics['f1'],
            'accuracy': window_metrics['accuracy'],
            'latency': {
                'p50': latency_stats.get('p50', 0.0),
                'p95': latency_stats.get('p95', 0.0),
                'p99': latency_stats.get('p99', 0.0),
                'mean': latency_stats.get('mean', 0.0)
            },
            'recent_anomalies': self.recent_anomalies[-20:]  # Last 20
        }
        
        # Write atomically
        self._write_metrics_atomic(metrics)
    
    async def run(self):
        """Run the pipeline continuously."""
        print("Starting pipeline...")
        print(f"Metrics will be written to: {self.metrics_file}")
        
        last_window_start = None
        current_window_logs: List[Tuple[Dict, float, bool]] = []
        
        try:
            async for log_line, gen_timestamp, is_anomaly_ground_truth in self.stream.stream():
                current_time = time.time()
                window_start = int(current_time)
                
                # Initialize first window
                if last_window_start is None:
                    last_window_start = window_start
                
                # Process window if we've moved to next second
                if window_start > last_window_start:
                    if current_window_logs:
                        # Extract features
                        features, metadata = self.feature_extractor.aggregate_window(
                            current_window_logs, last_window_start
                        )
                        
                        # Detect anomalies
                        X = np.array([features])
                        prediction = self.detector.predict(X)[0]
                        
                        # Record latency (simplified: generation to detection)
                        if current_window_logs:
                            first_log_time = min(log[1] for log in current_window_logs)
                            latency = current_time - first_log_time
                            self.latency_tracker.record(latency)
                        
                        # Store result
                        is_anomaly_gt = metadata.get('is_anomaly', False)
                        self.window_results.append((is_anomaly_gt, prediction))
                        
                        # Track recent anomalies
                        if prediction == -1:  # Anomaly detected
                            self.anomaly_timestamps.append(current_time)
                            anomaly_info = {
                                'timestamp': current_time,
                                'score': float(self.detector.score_samples(X)[0]),
                                'log_count': metadata.get('log_count', 0),
                                'error_rate': features[1],
                                'unique_ips': metadata.get('unique_ips', []),
                                'unique_users': metadata.get('unique_users', [])
                            }
                            self.recent_anomalies.append(anomaly_info)
                            
                            # Keep only last 100
                            if len(self.recent_anomalies) > 100:
                                self.recent_anomalies = self.recent_anomalies[-100:]
                        
                        # Update metrics store
                        self._update_metrics()
                    
                    # Start new window
                    current_window_logs = []
                    last_window_start = window_start
                
                # Parse and add to current window
                parsed = self.parser.parse(log_line)
                if parsed:
                    current_window_logs.append((parsed, gen_timestamp, is_anomaly_ground_truth))
        
        except KeyboardInterrupt:
            print("\nPipeline stopped by user.")
        except Exception as e:
            print(f"Pipeline error: {e}")
            raise


if __name__ == "__main__":
    import sys
    
    config_path = 'config.yaml'
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
    
    pipeline = Pipeline(config_path)
    asyncio.run(pipeline.run())
