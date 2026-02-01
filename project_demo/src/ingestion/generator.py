"""
Synthetic log generator with anomaly injection and ground truth labeling.

Generates normal logs (HTTP requests, auth events, system logs) and injects
anomalies (brute-force spikes, error bursts, unusual patterns) with ground truth
labels per time window.
"""

import asyncio
import random
import time
from datetime import datetime
from typing import AsyncIterator, Dict, Tuple


class LogGenerator:
    """Generates synthetic logs with configurable anomaly injection."""
    
    def __init__(self, base_rate: int = 100, anomaly_injection_after: int = 30, 
                 anomaly_duration: int = 5):
        """
        Initialize log generator.
        
        Args:
            base_rate: Normal logs per second
            anomaly_injection_after: Seconds before first anomaly injection
            anomaly_duration: Duration of anomaly injection in seconds
        """
        self.base_rate = base_rate
        self.anomaly_injection_after = anomaly_injection_after
        self.anomaly_duration = anomaly_duration
        self.start_time = None
        self.log_count = 0
        
        # Normal log patterns
        self.endpoints = ['/api/users', '/api/products', '/api/orders', '/api/auth', 
                         '/api/search', '/api/health', '/api/metrics', '/api/config']
        self.users = ['admin', 'user1', 'user2', 'user3', 'guest', 'service']
        self.ips = [f'192.168.1.{i}' for i in range(1, 50)]
        self.status_codes = [200, 200, 200, 200, 201, 301, 400, 401, 404, 500]  # weighted
        
    def _generate_normal_log(self, timestamp: datetime) -> str:
        """Generate a normal log line."""
        level = random.choices(['INFO', 'DEBUG', 'WARN'], weights=[70, 20, 10])[0]
        endpoint = random.choice(self.endpoints)
        method = random.choice(['GET', 'POST', 'PUT', 'DELETE'])
        user = random.choice(self.users)
        ip = random.choice(self.ips)
        status = random.choice(self.status_codes)
        response_time = random.randint(10, 500)
        
        message = f"{method} {endpoint}"
        return f"[{timestamp.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}] {level}: {message} [IP={ip}] [USER={user}] [ENDPOINT={endpoint}] [STATUS={status}] [RT={response_time}ms]"
    
    def _generate_brute_force_log(self, timestamp: datetime) -> str:
        """Generate a brute-force attack log (failed login)."""
        ip = random.choice(self.ips[:5])  # Few IPs
        user = random.choice(['admin', 'root', 'test'])
        return f"[{timestamp.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}] ERROR: Failed login attempt [IP={ip}] [USER={user}] [ENDPOINT=/api/auth] [STATUS=401] [RT=50ms]"
    
    def _generate_error_burst_log(self, timestamp: datetime) -> str:
        """Generate an error log."""
        endpoint = random.choice(self.endpoints)
        ip = random.choice(self.ips)
        return f"[{timestamp.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}] ERROR: Internal server error [IP={ip}] [USER=service] [ENDPOINT={endpoint}] [STATUS=500] [RT=2000ms]"
    
    def _generate_unusual_pattern_log(self, timestamp: datetime) -> str:
        """Generate unusual pattern log (single IP, many endpoints)."""
        ip = self.ips[0]  # Single IP
        endpoint = random.choice(self.endpoints)
        return f"[{timestamp.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}] INFO: GET {endpoint} [IP={ip}] [USER=guest] [ENDPOINT={endpoint}] [STATUS=200] [RT=100ms]"
    
    def is_anomaly_window(self, window_start: float) -> bool:
        """
        Check if a time window is anomalous based on anomaly injection schedule.
        
        A window is anomalous if anomaly injection is active during that window.
        
        Args:
            window_start: Window start time in seconds since start_time (already relative)
        """
        if self.start_time is None:
            return False
        
        # window_start is already elapsed seconds (int(elapsed) from generate_logs)
        elapsed = window_start
        anomaly_start = self.anomaly_injection_after
        anomaly_end = anomaly_start + self.anomaly_duration
        
        # Check if window overlaps with anomaly period
        # Window is 1 second, so check if window_start falls in anomaly period
        return anomaly_start <= elapsed < anomaly_end
    
    async def generate_logs(self) -> AsyncIterator[Tuple[str, float, bool]]:
        """
        Async generator yielding (log_line, timestamp, is_anomaly_window).
        
        Yields:
            Tuple of (log_line, timestamp, is_anomaly_window)
        """
        self.start_time = time.time()
        self.log_count = 0
        next_second_start = self.start_time
        
        while True:
            current_time = time.time()
            
            # Wait until we're in the next second
            if current_time < next_second_start:
                await asyncio.sleep(next_second_start - current_time)
                current_time = time.time()
            
            # Determine current window
            elapsed = current_time - self.start_time
            window_start = int(elapsed)
            
            # Determine if we're in anomaly injection period
            is_anomaly = self.is_anomaly_window(window_start)
            
            # Calculate target rate for this second
            if is_anomaly:
                # Anomaly injection: high rate with specific patterns
                target_rate = self.base_rate * 3  # 3x normal rate
            else:
                target_rate = self.base_rate
            
            # Generate logs for this second
            logs_this_second = 0
            second_start_time = time.time()
            next_second_start = second_start_time + 1.0
            
            while logs_this_second < target_rate:
                current_time = time.time()
                
                # Check if we've moved to next second
                if current_time >= next_second_start:
                    break
                
                # Generate log based on anomaly state
                if is_anomaly:
                    # Inject different anomaly types
                    anomaly_type = random.choice(['brute_force', 'error_burst', 'unusual_pattern'])
                    if anomaly_type == 'brute_force' and logs_this_second < target_rate * 0.4:
                        log_line = self._generate_brute_force_log(datetime.now())
                    elif anomaly_type == 'error_burst' and logs_this_second < target_rate * 0.3:
                        log_line = self._generate_error_burst_log(datetime.now())
                    else:
                        log_line = self._generate_unusual_pattern_log(datetime.now())
                else:
                    log_line = self._generate_normal_log(datetime.now())
                
                timestamp = time.time()
                yield (log_line, timestamp, is_anomaly)
                
                logs_this_second += 1
                self.log_count += 1
                
                # Rate limiting: sleep to maintain target rate
                if logs_this_second < target_rate:
                    time_remaining = next_second_start - time.time()
                    if time_remaining > 0:
                        sleep_time = min(
                            (1.0 / target_rate) * (1 - random.uniform(0, 0.2)),
                            time_remaining * 0.9  # Leave some buffer
                        )
                        await asyncio.sleep(sleep_time)
                    else:
                        break
