"""Prediction service for flaky test detection."""
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import joblib

from app.models.schemas import TestFeatures, TestPrediction, FlakyCategory
from app.services.feature_engineering import FeatureEngineer
from app.ml.explainability import (
    ModelExplainer,
    generate_explanation_text,
    predict_category_from_features
)
from app.core.config import settings


class FlakyTestPredictor:
    """Main predictor service for flaky tests."""
    
    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.scaler = None
        self.explainer = None
        self.feature_engineer = FeatureEngineer()
        
        if model_path is None:
            # Try to load default model
            model_dir = Path(settings.MODEL_PATH)
            potential_models = list(model_dir.glob("flaky_detector_*.pkl"))
            
            if potential_models:
                model_path = str(potential_models[0])
        
        if model_path and Path(model_path).exists():
            self.load_model(model_path)
    
    def load_model(self, model_path: str):
        """Load trained model and scaler."""
        from app.ml.advanced_models import FlakyTestClassifier
        
        try:
            self.model = FlakyTestClassifier.load(model_path)
            print(f"Model loaded from {model_path}")
            
            # Try to load scaler
            scaler_path = Path(settings.MODEL_PATH) / "feature_scaler.pkl"
            if scaler_path.exists():
                self.scaler = joblib.load(scaler_path)
                print(f"Scaler loaded from {scaler_path}")
            
            # Initialize explainer
            if self.model.model:
                self.explainer = ModelExplainer(
                    self.model.model,
                    self.model.feature_names or FeatureEngineer.get_feature_names()
                )
                print("Explainer initialized")
        
        except Exception as e:
            print(f"Error loading model: {e}")
            self.model = None
    
    def predict(self, features: TestFeatures) -> TestPrediction:
        """
        Predict if a test is flaky.
        
        Args:
            features: TestFeatures object with extracted features
        
        Returns:
            TestPrediction with probability, category, and explanation
        """
        if not self.model:
            # Fallback: use heuristics if model not loaded
            return self._heuristic_prediction(features)
        
        # Convert features to vector
        feature_vector = self.feature_engineer.to_feature_vector(features)
        feature_vector = feature_vector.reshape(1, -1)
        
        # Scale if scaler available
        if self.scaler:
            feature_vector = self.scaler.transform(feature_vector)
        
        # Predict probability
        proba = self.model.predict_proba(feature_vector)[0, 1]
        
        # Get SHAP explanation
        feature_importance = {}
        if self.explainer:
            feature_importance = self.explainer.explain_prediction(
                feature_vector[0],
                top_k=5
            )
        
        # Predict category
        feature_dict = {
            name: getattr(features, name.replace('log_', ''))
            for name in FeatureEngineer.get_feature_names()
            if hasattr(features, name.replace('log_', ''))
        }
        
        predicted_category = predict_category_from_features(
            feature_dict,
            feature_importance
        )
        
        # Generate explanation text
        explanation = self.explainer.generate_explanation_text(
            feature_importance,
            feature_dict,
            proba
        ) if self.explainer else f"Flakiness probability: {proba:.1%}"
        
        # Calculate confidence (based on distance from decision boundary)
        confidence = abs(2 * proba - 1)
        
        return TestPrediction(
            test_name=features.test_name,
            flaky_probability=float(proba),
            predicted_category=predicted_category,
            confidence=float(confidence),
            feature_importance=feature_importance,
            explanation=explanation
        )
    
    def _heuristic_prediction(self, features: TestFeatures) -> TestPrediction:
        """Fallback heuristic-based prediction when model is not available."""
        # Simple heuristic: combine flip rate, rerun pass rate, and static signals
        score = 0.0
        
        if features.flip_rate > 0.15:
            score += 0.3
        
        if features.rerun_pass_rate > 0.3:
            score += 0.3
        
        if features.has_sleep:
            score += 0.1
        
        if features.has_time_dependency:
            score += 0.1
        
        if features.has_random:
            score += 0.1
        
        if features.has_network_call:
            score += 0.08
        
        if features.has_concurrency:
            score += 0.08
        
        proba = min(score, 1.0)
        
        # Determine category
        if features.has_sleep or features.has_time_dependency:
            category = FlakyCategory.TIMING
        elif features.has_concurrency:
            category = FlakyCategory.CONCURRENCY
        elif features.has_network_call:
            category = FlakyCategory.NETWORK
        elif features.has_random:
            category = FlakyCategory.RANDOMNESS
        else:
            category = FlakyCategory.UNKNOWN
        
        explanation = f"Heuristic prediction (model not loaded). Probability: {proba:.1%}"
        
        return TestPrediction(
            test_name=features.test_name,
            flaky_probability=float(proba),
            predicted_category=category,
            confidence=0.5,
            feature_importance={},
            explanation=explanation
        )
