"""
Report generation for metrics and stress tests.

Writes JSON reports and generates Markdown summaries.
"""

import json
import time
from typing import Dict
from pathlib import Path


def write_json_report(data: Dict, filepath: str):
    """
    Write JSON report to file.
    
    Args:
        data: Dictionary with report data
        filepath: Output file path
    """
    # Ensure directory exists
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def generate_markdown_summary(metrics: Dict, filepath: str = None) -> str:
    """
    Generate Markdown summary from metrics.
    
    Args:
        metrics: Dictionary with metrics data
        filepath: Optional file path to write to
        
    Returns:
        Markdown string
    """
    lines = [
        "# Anomaly Detection Report",
        "",
        f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Performance Metrics",
        ""
    ]
    
    if 'precision' in metrics:
        lines.extend([
            f"- **Precision:** {metrics['precision']:.4f}",
            f"- **Recall:** {metrics['recall']:.4f}",
            f"- **F1-Score:** {metrics['f1']:.4f}",
            f"- **Accuracy:** {metrics.get('accuracy', 0):.4f}",
            ""
        ])
    
    if 'latency' in metrics:
        latency = metrics['latency']
        lines.extend([
            "## Latency Statistics",
            "",
            f"- **P50:** {latency.get('p50', 0):.4f}s",
            f"- **P95:** {latency.get('p95', 0):.4f}s",
            f"- **P99:** {latency.get('p99', 0):.4f}s",
            f"- **Mean:** {latency.get('mean', 0):.4f}s",
            ""
        ])
    
    if 'throughput' in metrics:
        lines.extend([
            "## Throughput",
            "",
            f"- **Logs/sec:** {metrics['throughput']:.2f}",
            ""
        ])
    
    markdown = "\n".join(lines)
    
    if filepath:
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'w') as f:
            f.write(markdown)
    
    return markdown
