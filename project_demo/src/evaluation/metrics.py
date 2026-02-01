"""
Evaluation metrics for anomaly detection.

Computes precision, recall, F1-score, and confusion matrix.
"""

from typing import List, Tuple
import numpy as np


def compute_metrics(y_true: List[bool], y_pred: List[int]) -> dict:
    """
    Compute precision, recall, F1-score, and confusion matrix.
    
    Args:
        y_true: Ground truth labels (True = anomaly, False = normal)
        y_pred: Predictions (-1 = anomaly, 1 = normal)
        
    Returns:
        Dictionary with metrics
    """
    # Convert predictions to boolean (anomaly = True)
    y_pred_bool = [pred == -1 for pred in y_pred]
    y_true_bool = np.array(y_true, dtype=bool)
    y_pred_bool = np.array(y_pred_bool, dtype=bool)
    
    # Confusion matrix
    tp = np.sum((y_true_bool) & (y_pred_bool))  # True positives
    fp = np.sum((~y_true_bool) & (y_pred_bool))  # False positives
    fn = np.sum((y_true_bool) & (~y_pred_bool))  # False negatives
    tn = np.sum((~y_true_bool) & (~y_pred_bool))  # True negatives
    
    # Metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    
    return {
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'accuracy': float(accuracy),
        'confusion_matrix': {
            'tp': int(tp),
            'fp': int(fp),
            'fn': int(fn),
            'tn': int(tn)
        }
    }


def compute_window_metrics(window_results: List[Tuple[bool, int]]) -> dict:
    """
    Compute metrics from a list of window results.
    
    Args:
        window_results: List of (is_anomaly_ground_truth, prediction) tuples
        
    Returns:
        Dictionary with metrics
    """
    y_true = [result[0] for result in window_results]
    y_pred = [result[1] for result in window_results]
    
    return compute_metrics(y_true, y_pred)
