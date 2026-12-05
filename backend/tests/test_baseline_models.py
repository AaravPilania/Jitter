"""Tests for baseline models."""
import pytest
import numpy as np
from app.ml.baseline_models import (
    RerunHeuristicBaseline,
    KeywordVocabularyBaseline,
    FlipRateBaseline,
    CombinedHeuristicBaseline,
)


def test_rerun_heuristic_baseline():
    """Test rerun heuristic baseline model."""
    model = RerunHeuristicBaseline(threshold=0.3)
    
    # Create test data (feature vector with rerun_pass_rate at index 7)
    X = np.array([
        [0.1, 0, 0.2, 1.0, 0.1, 0.1, 0.1, 0.5, 0, 0, 0, 0, 0, 0, 0, 1, 1],  # High rerun rate -> flaky
        [0.05, 0, 0.1, 1.0, 0.05, 0.05, 0.05, 0.1, 0, 0, 0, 0, 0, 0, 0, 1, 1],  # Low rerun rate -> stable
    ])
    y = np.array([1, 0])
    
    model.fit(X, y)
    predictions = model.predict(X)
    
    assert predictions[0] == 1  # Should predict flaky
    assert predictions[1] == 0  # Should predict stable


def test_keyword_vocabulary_baseline():
    """Test keyword vocabulary baseline model."""
    model = KeywordVocabularyBaseline()
    
    # Create test data with static features (indices 8-14)
    X = np.array([
        [0.1, 0, 0.2, 1.0, 0.1, 0.1, 0.1, 0.1, 1, 1, 1, 1, 0, 0, 0, 1, 1],  # Has sleep, time, random, network
        [0.05, 0, 0.1, 1.0, 0.05, 0.05, 0.05, 0.05, 0, 0, 0, 0, 0, 0, 0, 1, 1],  # No risky patterns
    ])
    y = np.array([1, 0])
    
    model.fit(X, y)
    predictions = model.predict(X)
    proba = model.predict_proba(X)
    
    assert proba[0, 1] > proba[1, 1]  # First test should have higher flaky probability


def test_flip_rate_baseline():
    """Test flip rate baseline model."""
    model = FlipRateBaseline(threshold=0.15)
    
    # Create test data (flip_rate at index 0)
    X = np.array([
        [0.3, 0, 0.2, 1.0, 0.1, 0.1, 0.1, 0.1, 0, 0, 0, 0, 0, 0, 0, 1, 1],  # High flip rate
        [0.05, 0, 0.1, 1.0, 0.05, 0.05, 0.05, 0.05, 0, 0, 0, 0, 0, 0, 0, 1, 1],  # Low flip rate
    ])
    y = np.array([1, 0])
    
    model.fit(X, y)
    predictions = model.predict(X)
    
    assert predictions[0] == 1
    assert predictions[1] == 0


def test_combined_heuristic_baseline():
    """Test combined heuristic baseline model."""
    model = CombinedHeuristicBaseline(rerun_weight=0.6, vocab_weight=0.4)
    
    X = np.array([
        [0.2, 0, 0.3, 1.0, 0.2, 0.2, 0.2, 0.6, 1, 1, 1, 0, 0, 0, 0, 1, 1],  # Clear flaky signals
        [0.02, 0, 0.05, 1.0, 0.01, 0.01, 0.01, 0.05, 0, 0, 0, 0, 0, 0, 0, 1, 1],  # Clear stable signals
    ])
    y = np.array([1, 0])
    
    model.fit(X, y)
    predictions = model.predict(X)
    proba = model.predict_proba(X)
    
    assert proba[0, 1] > 0.5  # First should be predicted as flaky
    assert proba[1, 1] < 0.5  # Second should be predicted as stable
