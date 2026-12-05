"""Baseline models for flaky test detection."""
from typing import List, Tuple
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from app.models.schemas import TestFeatures, FlakyCategory


class RerunHeuristicBaseline(BaseEstimator, ClassifierMixin):
    """
    Simple baseline: predict flaky if rerun_pass_rate is high.
    
    This captures the classic flaky pattern: test fails, then passes on rerun.
    """
    
    def __init__(self, threshold: float = 0.3):
        self.threshold = threshold
    
    def fit(self, X, y):
        """No training needed for heuristic."""
        return self
    
    def predict(self, X):
        """Predict based on rerun pass rate (feature index 7)."""
        if isinstance(X, list):
            X = np.array(X)
        
        # Feature index 7 is rerun_pass_rate
        rerun_pass_rate = X[:, 7] if X.ndim > 1 else X[7:8]
        return (rerun_pass_rate > self.threshold).astype(int)
    
    def predict_proba(self, X):
        """Return probabilities."""
        if isinstance(X, list):
            X = np.array(X)
        
        rerun_pass_rate = X[:, 7] if X.ndim > 1 else X[7:8]
        
        # Simple mapping: rerun_pass_rate directly as probability
        pos_proba = np.clip(rerun_pass_rate, 0, 1)
        neg_proba = 1 - pos_proba
        
        if X.ndim > 1:
            return np.column_stack([neg_proba, pos_proba])
        else:
            return np.array([[neg_proba[0], pos_proba[0]]])


class KeywordVocabularyBaseline(BaseEstimator, ClassifierMixin):
    """
    Vocabulary-based baseline: predict flaky based on static code features.
    
    Uses presence of sleep, time, random, network, async keywords.
    """
    
    def __init__(self):
        # Weights learned from training or set heuristically
        self.weights = {
            'has_sleep': 0.4,
            'has_time_dependency': 0.3,
            'has_random': 0.35,
            'has_network_call': 0.25,
            'has_async': 0.15,
            'has_concurrency': 0.2,
            'has_shared_state': 0.15,
        }
        self.threshold = 0.5
    
    def fit(self, X, y):
        """
        Could optimize weights, but for baseline we use heuristics.
        """
        return self
    
    def predict(self, X):
        """Predict based on weighted sum of static features."""
        proba = self.predict_proba(X)
        return (proba[:, 1] > self.threshold).astype(int)
    
    def predict_proba(self, X):
        """Return probabilities based on static features."""
        if isinstance(X, list):
            X = np.array(X)
        
        # Feature indices for static code signals (8-14)
        # 8: has_sleep, 9: has_time_dependency, 10: has_random,
        # 11: has_network_call, 12: has_async, 13: has_concurrency, 14: has_shared_state
        
        static_features = X[:, 8:15] if X.ndim > 1 else X[8:15].reshape(1, -1)
        
        weights_array = np.array([
            self.weights['has_sleep'],
            self.weights['has_time_dependency'],
            self.weights['has_random'],
            self.weights['has_network_call'],
            self.weights['has_async'],
            self.weights['has_concurrency'],
            self.weights['has_shared_state'],
        ])
        
        # Weighted sum, normalized
        scores = np.dot(static_features, weights_array)
        pos_proba = np.clip(scores / np.sum(weights_array), 0, 1)
        neg_proba = 1 - pos_proba
        
        return np.column_stack([neg_proba, pos_proba])


class CombinedHeuristicBaseline(BaseEstimator, ClassifierMixin):
    """
    Combined baseline: uses both execution patterns and static features.
    
    This is the strongest baseline before ML.
    """
    
    def __init__(self, rerun_weight: float = 0.6, vocab_weight: float = 0.4):
        self.rerun_model = RerunHeuristicBaseline()
        self.vocab_model = KeywordVocabularyBaseline()
        self.rerun_weight = rerun_weight
        self.vocab_weight = vocab_weight
        self.threshold = 0.5
    
    def fit(self, X, y):
        """Fit both sub-models."""
        self.rerun_model.fit(X, y)
        self.vocab_model.fit(X, y)
        return self
    
    def predict(self, X):
        """Predict based on weighted combination."""
        proba = self.predict_proba(X)
        return (proba[:, 1] > self.threshold).astype(int)
    
    def predict_proba(self, X):
        """Combine probabilities from both models."""
        rerun_proba = self.rerun_model.predict_proba(X)
        vocab_proba = self.vocab_model.predict_proba(X)
        
        combined_proba = (
            self.rerun_weight * rerun_proba +
            self.vocab_weight * vocab_proba
        )
        
        # Renormalize
        combined_proba = combined_proba / combined_proba.sum(axis=1, keepdims=True)
        
        return combined_proba


class FlipRateBaseline(BaseEstimator, ClassifierMixin):
    """
    Flip rate baseline: predict flaky if flip_rate is high.
    
    Flip rate measures pass/fail alternation - a strong flaky signal.
    """
    
    def __init__(self, threshold: float = 0.15):
        self.threshold = threshold
    
    def fit(self, X, y):
        """No training needed."""
        return self
    
    def predict(self, X):
        """Predict based on flip rate (feature index 0)."""
        if isinstance(X, list):
            X = np.array(X)
        
        flip_rate = X[:, 0] if X.ndim > 1 else X[0:1]
        return (flip_rate > self.threshold).astype(int)
    
    def predict_proba(self, X):
        """Return probabilities."""
        if isinstance(X, list):
            X = np.array(X)
        
        flip_rate = X[:, 0] if X.ndim > 1 else X[0:1]
        
        # Map flip_rate to probability (saturate at high values)
        pos_proba = np.clip(flip_rate / 0.5, 0, 1)  # Saturate at 50% flip rate
        neg_proba = 1 - pos_proba
        
        if X.ndim > 1:
            return np.column_stack([neg_proba, pos_proba])
        else:
            return np.array([[neg_proba[0], pos_proba[0]]])


def evaluate_baseline_models(X_train, y_train, X_test, y_test) -> dict:
    """Evaluate all baseline models and return results."""
    from sklearn.metrics import (
        precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score,
        confusion_matrix
    )
    
    baselines = {
        'rerun_heuristic': RerunHeuristicBaseline(),
        'keyword_vocabulary': KeywordVocabularyBaseline(),
        'flip_rate': FlipRateBaseline(),
        'combined_heuristic': CombinedHeuristicBaseline(),
    }
    
    results = {}
    
    for name, model in baselines.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        results[name] = {
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0,
            'pr_auc': average_precision_score(y_test, y_proba) if len(np.unique(y_test)) > 1 else 0,
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        }
    
    return results
