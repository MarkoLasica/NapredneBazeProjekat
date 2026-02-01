"""
Streamlit dashboard for real-time anomaly detection monitoring.

Displays metrics, anomalies, and latency statistics with auto-refresh.
"""

import json
import time
from pathlib import Path
from typing import Dict, Optional
import streamlit as st


def load_metrics(filepath: str, retry: bool = True) -> Optional[Dict]:
    """
    Load metrics from JSON file with retry logic for atomic writes.
    
    Args:
        filepath: Path to metrics JSON file
        retry: Whether to retry once if read fails
        
    Returns:
        Dictionary with metrics or None if read fails
    """
    import os
    # Try multiple path variations
    paths_to_try = [filepath]
    
    # If relative path, also try relative to current working directory
    if not os.path.isabs(filepath):
        cwd_path = os.path.join(os.getcwd(), filepath)
        paths_to_try.append(cwd_path)
        # Also try from project_demo directory
        if 'project_demo' not in cwd_path:
            project_demo_path = os.path.join(os.getcwd(), 'project_demo', filepath)
            paths_to_try.append(project_demo_path)
    
    for path in paths_to_try:
        if not os.path.exists(path):
            continue
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            if retry:
                # Retry once after brief delay
                time.sleep(0.1)
                try:
                    with open(path, 'r') as f:
                        return json.load(f)
                except:
                    continue
            continue
    
    return None


def render_dashboard(metrics_file: str = 'outputs/metrics.json', refresh_interval: int = 1):
    """
    Render Streamlit dashboard.
    
    Args:
        metrics_file: Path to metrics JSON file
        refresh_interval: Refresh interval in seconds
    """
    st.set_page_config(
        page_title="Log Anomaly Detection Dashboard",
        page_icon="📊",
        layout="wide"
    )
    
    st.title("📊 HPC Log Analysis - Real-Time Anomaly Detection")
    st.markdown("---")
    
    # Load metrics
    import os
    metrics = load_metrics(metrics_file)
    
    if metrics is None:
        st.warning("⚠️ Waiting for metrics data...")
        st.info("Start the live demo to begin generating metrics.")
        return
    
    # Main metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Logs/sec", f"{metrics.get('logs_per_sec', 0):.1f}")
    
    with col2:
        st.metric("Anomalies/sec", f"{metrics.get('anomalies_per_sec', 0):.1f}")
    
    with col3:
        st.metric("Anomalies (last 60s)", f"{metrics.get('anomalies_last_60s', 0)}")
    
    with col4:
        f1 = metrics.get('f1', 0)
        color = "normal" if f1 > 0.7 else "off"
        st.metric("F1-Score", f"{f1:.4f}", delta=None)
    
    st.markdown("---")
    
    # Performance metrics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Detection Performance")
        precision = metrics.get('precision', 0)
        recall = metrics.get('recall', 0)
        f1 = metrics.get('f1', 0)
        accuracy = metrics.get('accuracy', 0)
        
        st.write(f"**Precision:** {precision:.4f}")
        st.write(f"**Recall:** {recall:.4f}")
        st.write(f"**F1-Score:** {f1:.4f}")
        st.write(f"**Accuracy:** {accuracy:.4f}")
    
    with col2:
        st.subheader("Latency Percentiles")
        latency = metrics.get('latency', {})
        p50 = latency.get('p50', 0)
        p95 = latency.get('p95', 0)
        p99 = latency.get('p99', 0)
        mean_latency = latency.get('mean', 0)
        
        st.write(f"**P50:** {p50*1000:.2f}ms")
        st.write(f"**P95:** {p95*1000:.2f}ms")
        st.write(f"**P99:** {p99*1000:.2f}ms")
        st.write(f"**Mean:** {mean_latency*1000:.2f}ms")
    
    st.markdown("---")
    
    # Recent anomalies table
    st.subheader("Recent Anomalies (Last 20)")
    
    recent_anomalies = metrics.get('recent_anomalies', [])
    
    if recent_anomalies:
        # Convert to DataFrame for better display
        import pandas as pd
        
        df = pd.DataFrame(recent_anomalies)
        if not df.empty:
            # Format timestamp if present
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s', errors='coerce')
                df['timestamp'] = df['timestamp'].dt.strftime('%Y-%m-%d %H:%M:%S')
            
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No anomalies detected yet.")
    else:
        st.info("No anomalies detected yet.")
    
    st.markdown("---")
    
    # Footer
    st.caption(f"Last updated: {metrics.get('timestamp', 'N/A')}")
    st.caption(f"Auto-refresh every {refresh_interval} second(s)")
    
    # Auto-refresh at the end (after everything is rendered)
    if refresh_interval > 0:
        time.sleep(refresh_interval)
        st.rerun()


if __name__ == "__main__":
    import sys
    import os
    import yaml
    
    # Get project root (parent of src directory)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))
    
    # Load config - try to find it relative to project root
    config_path = os.path.join(project_root, 'config.yaml')
    if len(sys.argv) > 1:
        config_path = sys.argv[1]
        if not os.path.isabs(config_path):
            config_path = os.path.join(project_root, config_path)
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        dashboard_config = config.get('dashboard', {})
        metrics_file = dashboard_config.get('metrics_file', 'outputs/metrics.json')
        
        # Resolve metrics file path relative to project root if needed
        if not os.path.isabs(metrics_file):
            metrics_file = os.path.join(project_root, metrics_file)
        
        refresh_interval = dashboard_config.get('refresh_interval', 1)
        
        render_dashboard(metrics_file, refresh_interval)
    except FileNotFoundError as e:
        st.error(f"Config file not found: {config_path}")
        st.error(f"Error: {e}")
        # Try default metrics file location
        default_metrics = os.path.join(project_root, 'outputs', 'metrics.json')
        st.info(f"Trying default metrics file: {default_metrics}")
        render_dashboard(default_metrics, 1)
    except Exception as e:
        st.error(f"Error loading dashboard: {e}")
        import traceback
        st.code(traceback.format_exc())