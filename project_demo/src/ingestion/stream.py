"""
Async streaming interface for log ingestion.

Provides async generator for log lines with rate limiting and timestamp tracking.
"""

import asyncio
from typing import AsyncIterator, Tuple
from .generator import LogGenerator


class LogStream:
    """Async stream interface for log ingestion."""
    
    def __init__(self, generator: LogGenerator):
        """
        Initialize log stream.
        
        Args:
            generator: LogGenerator instance
        """
        self.generator = generator
        self.total_logs = 0
        self.start_time = None
    
    async def stream(self) -> AsyncIterator[Tuple[str, float, bool]]:
        """
        Async generator yielding log lines with timestamps and anomaly labels.
        
        Yields:
            Tuple of (log_line, timestamp, is_anomaly_window)
        """
        if self.start_time is None:
            self.start_time = asyncio.get_event_loop().time()
        
        async for log_line, timestamp, is_anomaly in self.generator.generate_logs():
            self.total_logs += 1
            yield (log_line, timestamp, is_anomaly)
    
    def get_stats(self) -> dict:
        """Get stream statistics."""
        if self.start_time is None:
            return {'total_logs': 0, 'logs_per_sec': 0.0}
        
        elapsed = asyncio.get_event_loop().time() - self.start_time
        logs_per_sec = self.total_logs / elapsed if elapsed > 0 else 0.0
        
        return {
            'total_logs': self.total_logs,
            'logs_per_sec': logs_per_sec
        }
