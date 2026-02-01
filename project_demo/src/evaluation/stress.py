"""
Stress testing module.

Tests system at different load levels (best-effort) and measures degradation.
"""

import asyncio
import time
from typing import Dict, List
import yaml

from ..ingestion.generator import LogGenerator
from ..ingestion.stream import LogStream
from ..processing.parser import LogParser
from ..processing.features import FeatureExtractor
from ..detection.model import AnomalyDetector
from ..evaluation.latency import LatencyTracker


class StressTestRunner:
    """Runs stress tests at different load levels."""
    
    def __init__(self, config_path: str = 'config.yaml'):
        """
        Initialize stress test runner.
        
        Args:
            config_path: Path to config file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.stress_config = self.config.get('stress_test', {})
        self.load_levels = self.stress_config.get('load_levels', [1000, 5000, 10000])
        self.duration_per_level = self.stress_config.get('duration_per_level', 30)
        
        # Load model - resolve path relative to config file location
        model_path = 'outputs/model.pkl'
        from pathlib import Path
        if not Path(model_path).is_absolute():
            config_dir = Path(config_path).parent
            model_path = str(config_dir / model_path)
        
        try:
            self.detector = AnomalyDetector.load(model_path)
        except FileNotFoundError:
            raise FileNotFoundError("Model must be trained first. Run train_model.py")
    
    async def run_load_test(self, load_level: int, duration: int) -> Dict:
        """
        Run a single load test.
        
        Args:
            load_level: Target logs per second (best-effort)
            duration: Test duration in seconds
            
        Returns:
            Dictionary with test results
        """
        print(f"Running stress test at {load_level} logs/sec for {duration} seconds...")
        
        # Setup components
        generator = LogGenerator(base_rate=load_level, anomaly_injection_after=9999)  # No anomalies
        stream = LogStream(generator)
        parser = LogParser()
        feature_extractor = FeatureExtractor(window_size=1)
        latency_tracker = LatencyTracker()
        
        # Statistics
        total_logs_processed = 0
        total_windows = 0
        dropped_logs = 0
        start_time = time.time()
        last_window_start = None
        current_window_logs = []
        
        try:
            async for log_line, gen_timestamp, is_anomaly in stream.stream():
                current_time = time.time()
                elapsed = current_time - start_time
                
                if elapsed >= duration:
                    break
                
                # Parse log
                parsed = parser.parse(log_line)
                if not parsed:
                    dropped_logs += 1
                    continue
                
                # Determine current window
                window_start = int(current_time)
                
                if last_window_start is None:
                    last_window_start = window_start
                    current_window_logs = []
                
                # Process window if we've moved to next second
                if window_start > last_window_start:
                    if current_window_logs:
                        # Extract features
                        features, metadata = feature_extractor.aggregate_window(
                            current_window_logs, last_window_start
                        )
                        
                        # Detect anomalies
                        import numpy as np
                        X = np.array([features])
                        try:
                            _ = self.detector.predict(X)
                            total_windows += 1
                        except:
                            pass
                    
                    # Start new window
                    current_window_logs = []
                    last_window_start = window_start
                
                # Add to current window
                current_window_logs.append((parsed, gen_timestamp, is_anomaly))
                total_logs_processed += 1
                
                # Measure latency (simplified: generation to processing)
                latency = current_time - gen_timestamp
                latency_tracker.record(latency)
        
        except asyncio.CancelledError:
            pass
        
        # Process remaining window
        if current_window_logs:
            features, metadata = feature_extractor.aggregate_window(
                current_window_logs, last_window_start
            )
            import numpy as np
            X = np.array([features])
            try:
                _ = self.detector.predict(X)
                total_windows += 1
            except:
                pass
        
        actual_duration = time.time() - start_time
        actual_throughput = total_logs_processed / actual_duration if actual_duration > 0 else 0
        
        latency_stats = latency_tracker.get_stats()
        
        return {
            'load_level': load_level,
            'duration': actual_duration,
            'total_logs_processed': total_logs_processed,
            'dropped_logs': dropped_logs,
            'throughput_logs_per_sec': actual_throughput,
            'windows_processed': total_windows,
            'latency': latency_stats
        }
    
    async def run_all_tests(self) -> List[Dict]:
        """
        Run stress tests at all load levels.
        
        Returns:
            List of test results
        """
        results = []
        
        for load_level in self.load_levels:
            result = await self.run_load_test(load_level, self.duration_per_level)
            results.append(result)
            
            # Brief pause between tests
            await asyncio.sleep(2)
        
        return results
    
    def generate_report(self, results: List[Dict]) -> Dict:
        """
        Generate stress test report.
        
        Args:
            results: List of test results
            
        Returns:
            Dictionary with report data
        """
        report = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'tests': results,
            'summary': {
                'total_tests': len(results),
                'load_levels_tested': [r['load_level'] for r in results]
            }
        }
        
        return report
