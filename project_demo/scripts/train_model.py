"""
Train Isolation Forest model on normal log data.

Generates normal logs, extracts features, and trains the model.
"""

import asyncio
import sys
from pathlib import Path
import numpy as np
import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.generator import LogGenerator
from src.ingestion.stream import LogStream
from src.processing.parser import LogParser
from src.processing.features import FeatureExtractor
from src.detection.model import AnomalyDetector


async def train_model(config_path: str = 'config.yaml', training_duration: int = 60):
    """
    Train Isolation Forest model on normal logs.
    
    Args:
        config_path: Path to config file
        training_duration: Duration of training data generation in seconds
    """
    print(f"Loading config from {config_path}...")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    model_config = config.get('model', {})
    proc_config = config.get('processing', {})
    
    # Initialize components
    generator = LogGenerator(base_rate=100, anomaly_injection_after=99999)  # No anomalies
    stream = LogStream(generator)
    parser = LogParser()
    feature_extractor = FeatureExtractor(window_size=proc_config.get('window_size', 1))
    
    print(f"Generating {training_duration} seconds of normal log data...")
    
    # Collect training features
    training_features = []
    last_window_start = None
    current_window_logs = []
    start_time = asyncio.get_event_loop().time()
    
    async for log_line, timestamp, is_anomaly in stream.stream():
        current_time = asyncio.get_event_loop().time()
        elapsed = current_time - start_time
        
        if elapsed >= training_duration:
            break
        
        window_start = int(current_time)
        
        if last_window_start is None:
            last_window_start = window_start
        
        if window_start > last_window_start:
            if current_window_logs:
                features, metadata = feature_extractor.aggregate_window(
                    current_window_logs, last_window_start
                )
                training_features.append(features)
            
            current_window_logs = []
            last_window_start = window_start
        
        parsed = parser.parse(log_line)
        if parsed:
            current_window_logs.append((parsed, timestamp, is_anomaly))
    
    # Process remaining window
    if current_window_logs:
        features, metadata = feature_extractor.aggregate_window(
            current_window_logs, last_window_start
        )
        training_features.append(features)
    
    if not training_features:
        print("ERROR: No training features collected!")
        return
    
    print(f"Collected {len(training_features)} training windows")
    
    # Convert to numpy array
    X_train = np.array(training_features)
    print(f"Training data shape: {X_train.shape}")
    
    # Train model
    print("Training Isolation Forest model...")
    detector = AnomalyDetector(
        contamination=model_config.get('contamination', 0.1),
        n_estimators=model_config.get('n_estimators', 100),
        baseline_threshold=model_config.get('baseline_threshold')
    )
    
    detector.fit(X_train)
    
    # Save model - resolve path relative to config file location
    model_path = 'outputs/model.pkl'
    if not Path(model_path).is_absolute():
        config_dir = Path(config_path).parent
        model_path = str(config_dir / model_path)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    detector.save(model_path)
    
    print(f"Model trained and saved to {model_path}")
    print(f"Model parameters: contamination={detector.contamination}, n_estimators={detector.n_estimators}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Isolation Forest model')
    parser.add_argument('--config', type=str, default='config.yaml', help='Config file path')
    parser.add_argument('--duration', type=int, default=60, help='Training duration in seconds')
    
    args = parser.parse_args()
    
    asyncio.run(train_model(args.config, args.duration))
