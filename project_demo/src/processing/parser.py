"""
Log parser for converting raw log lines to structured dictionaries.

Parses log lines in format:
[TIMESTAMP] LEVEL: MESSAGE [IP=...] [USER=...] [ENDPOINT=...] [STATUS=...] [RT=...ms]
"""

import re
from datetime import datetime
from typing import Dict, Optional


class LogParser:
    """Parser for structured log lines."""
    
    # Regex pattern for log line
    LOG_PATTERN = re.compile(
        r'\[(?P<timestamp>[^\]]+)\]\s+'
        r'(?P<level>\w+):\s+'
        r'(?P<message>[^\[]+)\s+'
        r'(?:\[IP=(?P<ip>[^\]]+)\])?\s*'
        r'(?:\[USER=(?P<user>[^\]]+)\])?\s*'
        r'(?:\[ENDPOINT=(?P<endpoint>[^\]]+)\])?\s*'
        r'(?:\[STATUS=(?P<status>\d+)\])?\s*'
        r'(?:\[RT=(?P<response_time>\d+)ms\])?'
    )
    
    def parse(self, log_line: str) -> Optional[Dict]:
        """
        Parse a log line into structured dictionary.
        
        Args:
            log_line: Raw log line string
            
        Returns:
            Dictionary with parsed fields or None if parsing fails
        """
        match = self.LOG_PATTERN.match(log_line.strip())
        if not match:
            return None
        
        result = match.groupdict()
        
        # Parse timestamp
        try:
            # Try parsing with milliseconds
            timestamp_str = result['timestamp']
            if '.' in timestamp_str:
                dt = datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S.%f')
            else:
                dt = datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S')
            result['timestamp'] = dt
        except ValueError:
            result['timestamp'] = None
        
        # Convert status to int if present
        if result['status']:
            try:
                result['status'] = int(result['status'])
            except (ValueError, TypeError):
                result['status'] = None
        else:
            result['status'] = None
        
        # Convert response_time to int if present
        if result['response_time']:
            try:
                result['response_time'] = int(result['response_time'])
            except (ValueError, TypeError):
                result['response_time'] = None
        else:
            result['response_time'] = None
        
        # Determine if it's an error
        result['is_error'] = result['level'] in ['ERROR', 'CRITICAL', 'FATAL']
        
        return result
