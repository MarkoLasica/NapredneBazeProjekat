"""
Evaluate trained model on test data.

Generates test data with known anomalies and evaluates model performance.
"""

import asyncio
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ingestion.generator import LogGenerator
from src.ingestion.stream import LogStream
from src.processing.parser import LogParser
from src.processing.features import FeatureExtractor
from src.detection.model import AnomalyDetector
from src.evaluation.metrics import compute_metrics


async def evaluate_model(config_path: str = 'config.yaml', test_duration: int = 120):
    """
    Evaluate trained model on test data with known anomalies.
    
    Args:
        config_path: Path to config file
        test_duration: Duration of test data generation in seconds
    """
    print(f"Loading config from {config_path}...")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    proc_config = config.get('processing', {})
    gen_config = config.get('generator', {})
    
    # Load model
    model_path = 'outputs/model.pkl'
    if not Path(model_path).is_absolute():
        config_dir = Path(config_path).parent
        model_path = str(config_dir / model_path)
    
    try:
        print(f"Loading model from {model_path}...")
        detector = AnomalyDetector.load(model_path)
        print(f"Model loaded: contamination={detector.contamination}, n_estimators={detector.n_estimators}")
    except FileNotFoundError:
        print(f"ERROR: Model not found at {model_path}")
        print("Please train the model first: python scripts/train_model.py")
        return
    
    # Initialize components
    generator = LogGenerator(
        base_rate=gen_config.get('base_rate', 100),
        anomaly_injection_after=30,  # Inject anomalies after 30 seconds
        anomaly_duration=10  # 10 seconds of anomalies for testing
    )
    stream = LogStream(generator)
    parser = LogParser()
    feature_extractor = FeatureExtractor(window_size=proc_config.get('window_size', 1))
    
    print(f"\nGenerating {test_duration} seconds of test data (with anomalies after 30s)...")
    print("=" * 60)
    
    # Collect test results
    window_results = []  # (ground_truth, prediction, features)
    all_features = []
    all_labels = []
    all_predictions = []
    
    last_window_start = None
    current_window_logs = []
    start_time = asyncio.get_event_loop().time()
    
    async for log_line, timestamp, is_anomaly_ground_truth in stream.stream():
        current_time = asyncio.get_event_loop().time()
        elapsed = current_time - start_time
        
        if elapsed >= test_duration:
            break
        
        window_start = int(current_time - start_time)
        
        if last_window_start is None:
            last_window_start = window_start
        
        if window_start > last_window_start:
            if current_window_logs:
                # Extract features
                features, metadata = feature_extractor.aggregate_window(
                    current_window_logs, last_window_start
                )
                
                # Predict
                X = np.array([features])
                prediction = detector.predict(X)[0]
                score = detector.score_samples(X)[0]
                
                # Store results
                is_anomaly_gt = metadata.get('is_anomaly', False)
                window_results.append((is_anomaly_gt, prediction, features, score))
                all_features.append(features)
                all_labels.append(1 if is_anomaly_gt else 0)
                all_predictions.append(-1 if prediction == -1 else 1)
            
            current_window_logs = []
            last_window_start = window_start
        
        parsed = parser.parse(log_line)
        if parsed:
            current_window_logs.append((parsed, timestamp, is_anomaly_ground_truth))
    
    # Process remaining window
    if current_window_logs:
        features, metadata = feature_extractor.aggregate_window(
            current_window_logs, last_window_start
        )
        X = np.array([features])
        prediction = detector.predict(X)[0]
        score = detector.score_samples(X)[0]
        is_anomaly_gt = metadata.get('is_anomaly', False)
        window_results.append((is_anomaly_gt, prediction, features, score))
        all_features.append(features)
        all_labels.append(1 if is_anomaly_gt else 0)
        all_predictions.append(-1 if prediction == -1 else 1)
    
    if not window_results:
        print("ERROR: No test data collected!")
        return
    
    print(f"\nCollected {len(window_results)} test windows")
    print("=" * 60)
    
    # Compute metrics
    y_true = [result[0] for result in window_results]
    y_pred = [result[1] for result in window_results]
    
    metrics = compute_metrics(y_true, y_pred)
    
    # Save evaluation results to JSON
    import json
    eval_results_file = config_dir / 'outputs/evaluation_results.json'
    eval_data = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'test_duration': test_duration,
        'total_windows': len(window_results),
        'true_anomalies': sum(y_true),
        'predicted_anomalies': sum(1 for p in y_pred if p == -1),
        'metrics': metrics,
        'confusion_matrix': metrics.get('confusion_matrix', {}),
        'feature_statistics': {}
    }
    
    # Add feature statistics
    all_features_array = np.array(all_features)
    normal_features = all_features_array[[not label for label in y_true]]
    anomaly_features = all_features_array[y_true]
    
    if len(normal_features) > 0 and len(anomaly_features) > 0:
        feature_names = ['log_count', 'error_rate', 'unique_ips', 'unique_users', 
                        'status_4xx_rate', 'status_5xx_rate', 'avg_response_time']
        
        feature_stats = {}
        for i, name in enumerate(feature_names):
            normal_mean = float(np.mean(normal_features[:, i]))
            anomaly_mean = float(np.mean(anomaly_features[:, i])) if len(anomaly_features) > 0 else 0.0
            diff = anomaly_mean - normal_mean
            feature_stats[name] = {
                'normal_mean': normal_mean,
                'anomaly_mean': anomaly_mean,
                'difference': diff
            }
        eval_data['feature_statistics'] = feature_stats
    
    eval_results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(eval_results_file, 'w') as f:
        json.dump(eval_data, f, indent=2)
    
    print(f"\nEvaluation results saved to: {eval_results_file}")
    
    # Print results
    print("\n[MODEL EVALUATION RESULTS]")
    print("=" * 60)
    print(f"Total windows: {len(window_results)}")
    print(f"True anomalies: {sum(y_true)}")
    print(f"Predicted anomalies: {sum(1 for p in y_pred if p == -1)}")
    print(f"True positives: {metrics['confusion_matrix']['tp']}")
    print(f"False positives: {metrics['confusion_matrix']['fp']}")
    print(f"False negatives: {metrics['confusion_matrix']['fn']}")
    print(f"True negatives: {metrics['confusion_matrix']['tn']}")
    print("\n" + "-" * 60)
    print("Performance Metrics:")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1-Score:  {metrics['f1']:.4f}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print("=" * 60)
    
    # Analyze feature distributions
    print("\n[FEATURE ANALYSIS]")
    print("=" * 60)
    all_features_array = np.array(all_features)
    normal_features = all_features_array[[not label for label in y_true]]
    anomaly_features = all_features_array[y_true]
    
    if len(normal_features) > 0 and len(anomaly_features) > 0:
        feature_names = ['log_count', 'error_rate', 'unique_ips', 'unique_users', 
                        'status_4xx_rate', 'status_5xx_rate', 'avg_response_time']
        
        print("\nFeature Statistics (Normal vs Anomaly):")
        print(f"{'Feature':<20} {'Normal Mean':<15} {'Anomaly Mean':<15} {'Difference':<15}")
        print("-" * 65)
        
        for i, name in enumerate(feature_names):
            normal_mean = np.mean(normal_features[:, i])
            anomaly_mean = np.mean(anomaly_features[:, i]) if len(anomaly_features) > 0 else 0
            diff = anomaly_mean - normal_mean
            print(f"{name:<20} {normal_mean:<15.4f} {anomaly_mean:<15.4f} {diff:<15.4f}")
    
    # Analyze predictions by window
    print("\n[PREDICTION ANALYSIS]")
    print("=" * 60)
    
    # Windows where we correctly detected anomalies
    true_positives = [r for r in window_results if r[0] and r[1] == -1]
    # Windows where we missed anomalies
    false_negatives = [r for r in window_results if r[0] and r[1] == 1]
    # Windows where we incorrectly flagged as anomalies
    false_positives = [r for r in window_results if not r[0] and r[1] == -1]
    
    print(f"\nTrue Positives (correctly detected): {len(true_positives)}")
    if true_positives:
        avg_score_tp = np.mean([r[3] for r in true_positives])
        print(f"  Average anomaly score: {avg_score_tp:.4f}")
    
    print(f"\nFalse Negatives (missed anomalies): {len(false_negatives)}")
    if false_negatives:
        avg_score_fn = np.mean([r[3] for r in false_negatives])
        print(f"  Average anomaly score: {avg_score_fn:.4f}")
        print("  WARNING: Model is missing some anomalies - consider:")
        print("     - Lower contamination parameter")
        print("     - More training data")
        print("     - Better feature engineering")
    
    print(f"\nFalse Positives (incorrectly flagged): {len(false_positives)}")
    if false_positives:
        avg_score_fp = np.mean([r[3] for r in false_positives])
        print(f"  Average anomaly score: {avg_score_fp:.4f}")
        print("  WARNING: Model is too sensitive - consider:")
        print("     - Higher contamination parameter")
        print("     - More diverse training data")
    
    print("\n" + "=" * 60)
    
    # Recommendations
    print("\n[RECOMMENDATIONS]")
    print("=" * 60)
    
    if metrics['precision'] < 0.5:
        print("WARNING: Low Precision: Model has many false positives")
        print("   -> Increase contamination parameter (e.g., 0.1)")
        print("   -> Train on more diverse normal data")
    
    if metrics['recall'] < 0.7:
        print("WARNING: Low Recall: Model is missing anomalies")
        print("   -> Decrease contamination parameter (e.g., 0.03)")
        print("   -> Ensure training data is truly normal")
    
    if metrics['f1'] < 0.5:
        print("WARNING: Low F1-Score: Overall performance needs improvement")
        print("   -> Retrain with more data (longer training duration)")
        print("   -> Adjust contamination based on precision/recall trade-off")
    
    if metrics['precision'] >= 0.5 and metrics['recall'] >= 0.7 and metrics['f1'] >= 0.6:
        print("SUCCESS: Model performance looks good!")
        print("   Consider fine-tuning contamination for your specific use case.")
    
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate trained model')
    parser.add_argument('--config', type=str, default='config.yaml', help='Config file path')
    parser.add_argument('--duration', type=int, default=120, help='Test duration in seconds')
    
    args = parser.parse_args()
    
    asyncio.run(evaluate_model(args.config, args.duration))
