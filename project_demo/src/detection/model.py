"""
Anomaly detection models.

Primary: Isolation Forest
Optional: Simple baseline threshold (error_rate) for comparison.
"""

import pickle
from typing import List, Optional
import numpy as np
from sklearn.ensemble import IsolationForest


class AnomalyDetector:
    """Anomaly detector using Isolation Forest with optional baseline."""
    
    def __init__(self, contamination: float = 0.1, n_estimators: int = 100,
                 baseline_threshold: Optional[float] = None):
        """
        Initialize anomaly detector.
        
        Args:
            contamination: Expected proportion of anomalies (Isolation Forest)
            n_estimators: Number of trees in Isolation Forest
            baseline_threshold: Error rate threshold for baseline comparison (None to disable)
        """
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.baseline_threshold = baseline_threshold
        
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            random_state=42
        )
        self.is_fitted = False
    
    def fit(self, X: np.ndarray):
        """
        Train the Isolation Forest model on normal data.
        
        Args:
            X: Feature matrix (n_samples, n_features)
        """
        self.model.fit(X)
        self.is_fitted = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict anomalies (-1 for anomaly, 1 for normal).
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            Array of predictions (-1: anomaly, 1: normal)
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        return self.model.predict(X)
    
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """
        Get anomaly scores (lower = more anomalous).
        
        Args:
            X: Feature matrix (n_samples, n_features)
            
        Returns:
            Array of anomaly scores
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")
        
        return self.model.score_samples(X)
    
    def predict_with_baseline(self, X: np.ndarray, error_rates: Optional[np.ndarray] = None) -> dict:
        """
        Predict using both Isolation Forest and baseline threshold.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            error_rates: Optional array of error rates (feature index 1) for baseline
            
        Returns:
            Dictionary with 'isolation_forest' and 'baseline' predictions
        """
        if_predictions = self.predict(X)
        
        result = {
            'isolation_forest': if_predictions,
            'baseline': None
        }
        
        if self.baseline_threshold is not None and error_rates is not None:
            # Baseline: anomaly if error_rate > threshold
            baseline_predictions = np.where(error_rates > self.baseline_threshold, -1, 1)
            result['baseline'] = baseline_predictions
        elif self.baseline_threshold is not None:
            # Extract error_rate from feature matrix (index 1)
            error_rates = X[:, 1]
            baseline_predictions = np.where(error_rates > self.baseline_threshold, -1, 1)
            result['baseline'] = baseline_predictions
        
        return result
    
    def save(self, filepath: str):
        """Save model to file."""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'contamination': self.contamination,
                'n_estimators': self.n_estimators,
                'baseline_threshold': self.baseline_threshold,
                'is_fitted': self.is_fitted
            }, f)
    
    @classmethod
    def load(cls, filepath: str) -> 'AnomalyDetector':
        """Load model from file."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        detector = cls(
            contamination=data['contamination'],
            n_estimators=data['n_estimators'],
            baseline_threshold=data['baseline_threshold']
        )
        detector.model = data['model']
        detector.is_fitted = data['is_fitted']
        
        return detector
