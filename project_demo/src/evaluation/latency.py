"""
Latency measurement and percentile computation.

Tracks end-to-end latency (generation → detection) and computes percentiles.
"""

from collections import deque
from typing import List, Optional
import numpy as np


class LatencyTracker:
    """Tracks latencies and computes percentiles."""
    
    def __init__(self, max_samples: int = 10000):
        """
        Initialize latency tracker.
        
        Args:
            max_samples: Maximum number of samples to keep in memory
        """
        self.latencies = deque(maxlen=max_samples)
        self.max_samples = max_samples
    
    def record(self, latency: float):
        """
        Record a latency measurement.
        
        Args:
            latency: Latency in seconds
        """
        self.latencies.append(latency)
    
    def get_percentiles(self, percentiles: List[float] = [50, 95, 99]) -> dict:
        """
        Compute latency percentiles.
        
        Args:
            percentiles: List of percentiles to compute (default: [50, 95, 99])
            
        Returns:
            Dictionary mapping percentile names to values
        """
        if not self.latencies:
            return {f'p{p}': 0.0 for p in percentiles}
        
        latencies_array = np.array(self.latencies)
        result = {}
        
        for p in percentiles:
            value = np.percentile(latencies_array, p)
            result[f'p{p}'] = float(value)
        
        return result
    
    def get_stats(self) -> dict:
        """
        Get latency statistics.
        
        Returns:
            Dictionary with count, mean, min, max, and percentiles
        """
        if not self.latencies:
            return {
                'count': 0,
                'mean': 0.0,
                'min': 0.0,
                'max': 0.0,
                'p50': 0.0,
                'p95': 0.0,
                'p99': 0.0
            }
        
        latencies_array = np.array(self.latencies)
        
        stats = {
            'count': len(self.latencies),
            'mean': float(np.mean(latencies_array)),
            'min': float(np.min(latencies_array)),
            'max': float(np.max(latencies_array))
        }
        
        stats.update(self.get_percentiles([50, 95, 99]))
        
        return stats
    
    def clear(self):
        """Clear all recorded latencies."""
        self.latencies.clear()
