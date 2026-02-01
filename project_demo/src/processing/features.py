"""
Feature extraction from log windows.

Aggregates logs into 1-second windows and extracts numeric features for anomaly detection.
"""

from collections import defaultdict
from typing import Dict, List, Tuple


class FeatureExtractor:
    """Extracts features from log windows."""
    
    def __init__(self, window_size: int = 1):
        """
        Initialize feature extractor.
        
        Args:
            window_size: Window size in seconds (default: 1)
        """
        self.window_size = window_size
    
    def extract_features(self, logs: List[Dict], window_start: float, 
                        is_anomaly: bool) -> Tuple[List[float], Dict]:
        """
        Extract features from a window of logs.
        
        Args:
            logs: List of parsed log dictionaries
            window_start: Start timestamp of the window
            is_anomaly: Ground truth label for this window
            
        Returns:
            Tuple of (feature_vector, metadata_dict)
        """
        if not logs:
            # Empty window: return zero features
            features = [0.0] * 7
            metadata = {
                'window_start': window_start,
                'log_count': 0,
                'is_anomaly': is_anomaly
            }
            return features, metadata
        
        # Initialize counters
        total_logs = len(logs)
        error_count = 0
        unique_ips = set()
        unique_users = set()
        status_4xx_count = 0
        status_5xx_count = 0
        response_times = []
        
        # Aggregate statistics
        for log in logs:
            if log.get('is_error'):
                error_count += 1
            
            if log.get('ip'):
                unique_ips.add(log['ip'])
            
            if log.get('user'):
                unique_users.add(log['user'])
            
            status = log.get('status')
            if status:
                if 400 <= status < 500:
                    status_4xx_count += 1
                elif 500 <= status < 600:
                    status_5xx_count += 1
            
            if log.get('response_time'):
                response_times.append(log['response_time'])
        
        # Compute features
        error_rate = error_count / total_logs if total_logs > 0 else 0.0
        unique_ips_count = len(unique_ips)
        unique_users_count = len(unique_users)
        status_4xx_rate = status_4xx_count / total_logs if total_logs > 0 else 0.0
        status_5xx_rate = status_5xx_count / total_logs if total_logs > 0 else 0.0
        avg_response_time = sum(response_times) / len(response_times) if response_times else 0.0
        
        # Feature vector: 7 features
        features = [
            float(total_logs),           # log_count
            error_rate,                  # error_rate
            float(unique_ips_count),     # unique_ips
            float(unique_users_count),   # unique_users
            status_4xx_rate,             # status_4xx_rate
            status_5xx_rate,             # status_5xx_rate
            avg_response_time            # avg_response_time
        ]
        
        metadata = {
            'window_start': window_start,
            'log_count': total_logs,
            'is_anomaly': is_anomaly,
            'unique_ips': list(unique_ips),
            'unique_users': list(unique_users)
        }
        
        return features, metadata
    
    def aggregate_window(self, logs_with_timestamps: List[Tuple[Dict, float, bool]], 
                        window_start: float) -> Tuple[List[float], Dict]:
        """
        Aggregate logs into a window and extract features.
        
        Args:
            logs_with_timestamps: List of (parsed_log, timestamp, is_anomaly) tuples
            window_start: Start timestamp of the window
            
        Returns:
            Tuple of (feature_vector, metadata_dict)
        """
        # Extract logs and determine anomaly label (if any log in window is anomalous)
        logs = []
        is_anomaly = False
        
        for log, timestamp, label in logs_with_timestamps:
            logs.append(log)
            if label:
                is_anomaly = True
        
        return self.extract_features(logs, window_start, is_anomaly)
