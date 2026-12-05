"""Explainability module for model interpretations."""
import numpy as np
from typing import Dict, List, Optional
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("WARNING: SHAP not available, using feature importance fallback")

from app.models.schemas import FlakyCategory


class ModelExplainer:
    """Generate explanations for flaky test predictions using SHAP."""
    
    def __init__(self, model, feature_names: List[str]):
        self.model = model
        self.feature_names = feature_names
        self.explainer = None
        self._initialize_explainer()
    
    def _initialize_explainer(self):
        """Initialize SHAP explainer based on model type."""
        if not SHAP_AVAILABLE:
            self.explainer = None
            return
        
        model_type = type(self.model).__name__
        
        try:
            if 'XGB' in model_type:
                self.explainer = shap.TreeExplainer(self.model)
            elif 'LGBM' in model_type or 'LightGBM' in model_type:
                self.explainer = shap.TreeExplainer(self.model)
            elif 'RandomForest' in model_type or 'GradientBoosting' in model_type:
                self.explainer = shap.TreeExplainer(self.model)
            else:
                # Fallback to kernel explainer (slower but model-agnostic)
                self.explainer = None
        except Exception as e:
            print(f"Could not initialize SHAP explainer: {e}")
            self.explainer = None
    
    def explain_prediction(
        self,
        X_instance: np.ndarray,
        top_k: int = 5
    ) -> Dict[str, float]:
        """
        Explain a single prediction.
        
        Returns the top-k most important features and their SHAP values.
        """
        if self.explainer is None:
            # Fallback: return feature importances
            if hasattr(self.model, 'feature_importances_'):
                importances = self.model.feature_importances_
                return dict(zip(self.feature_names, importances))
            return {}
        
        # Get SHAP values
        if X_instance.ndim == 1:
            X_instance = X_instance.reshape(1, -1)
        
        shap_values = self.explainer.shap_values(X_instance)
        
        # For binary classification, shap_values might be a list
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Positive class
        
        # Get values for the single instance
        if shap_values.ndim > 1:
            shap_values = shap_values[0]
        
        # Sort by absolute SHAP value
        indices = np.argsort(np.abs(shap_values))[::-1][:top_k]
        
        explanation = {}
        for idx in indices:
            feature_name = self.feature_names[idx]
            shap_value = float(shap_values[idx])
            explanation[feature_name] = shap_value
        
        return explanation
    
    def explain_batch(
        self,
        X_batch: np.ndarray,
        top_k: int = 5
    ) -> List[Dict[str, float]]:
        """Explain multiple predictions."""
        explanations = []
        
        for i in range(X_batch.shape[0]):
            explanation = self.explain_prediction(X_batch[i], top_k=top_k)
            explanations.append(explanation)
        
        return explanations
    
    def get_global_importance(self) -> Dict[str, float]:
        """Get global feature importance across all predictions."""
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            return dict(zip(self.feature_names, importances))
        
        return {}
    
    def generate_explanation_text(
        self,
        shap_values: Dict[str, float],
        feature_values: Dict[str, float],
        prediction_proba: float
    ) -> str:
        """
        Generate human-readable explanation text.
        
        Args:
            shap_values: SHAP values for each feature
            feature_values: Actual feature values
            prediction_proba: Predicted probability of being flaky
        
        Returns:
            Human-readable explanation string
        """
        if prediction_proba < 0.3:
            risk_level = "low"
        elif prediction_proba < 0.7:
            risk_level = "medium"
        else:
            risk_level = "high"
        
        explanation_parts = [
            f"This test has a {risk_level} risk of being flaky (probability: {prediction_proba:.1%})."
        ]
        
        # Sort features by absolute SHAP value
        sorted_features = sorted(
            shap_values.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )
        
        # Generate explanation for top contributing factors
        if sorted_features:
            explanation_parts.append("\nKey factors:")
            
            for feature_name, shap_value in sorted_features[:3]:
                feature_value = feature_values.get(feature_name, 'N/A')
                direction = "increases" if shap_value > 0 else "decreases"
                
                # Custom messages for each feature
                if feature_name == 'flip_rate':
                    if feature_value != 'N/A' and feature_value > 0.1:
                        explanation_parts.append(
                            f"- Test results flip frequently ({feature_value:.1%} flip rate), "
                            f"which {direction} flakiness risk"
                        )
                
                elif feature_name == 'rerun_pass_rate':
                    if feature_value != 'N/A' and feature_value > 0.2:
                        explanation_parts.append(
                            f"- Test often passes on rerun after failing ({feature_value:.1%}), "
                            f"a classic flaky pattern"
                        )
                
                elif feature_name == 'has_sleep':
                    if feature_value:
                        explanation_parts.append(
                            f"- Test contains sleep/delay calls, which {direction} timing-related flakiness"
                        )
                
                elif feature_name == 'has_time_dependency':
                    if feature_value:
                        explanation_parts.append(
                            f"- Test depends on system time, which {direction} flakiness risk"
                        )
                
                elif feature_name == 'has_random':
                    if feature_value:
                        explanation_parts.append(
                            f"- Test uses randomness, which {direction} non-deterministic behavior"
                        )
                
                elif feature_name == 'has_network_call':
                    if feature_value:
                        explanation_parts.append(
                            f"- Test makes network calls, which {direction} flakiness from network issues"
                        )
                
                elif feature_name == 'has_concurrency':
                    if feature_value:
                        explanation_parts.append(
                            f"- Test uses concurrency/threading, which {direction} race condition risk"
                        )
                
                elif feature_name == 'duration_cv':
                    if feature_value != 'N/A' and feature_value > 0.3:
                        explanation_parts.append(
                            f"- Test duration varies significantly (CV: {feature_value:.2f}), "
                            f"indicating timing instability"
                        )
                
                else:
                    # Generic message
                    explanation_parts.append(
                        f"- {feature_name}: {feature_value} ({direction} risk)"
                    )
        
        return "\n".join(explanation_parts)


def predict_category_from_features(
    feature_values: Dict[str, float],
    shap_values: Dict[str, float]
) -> FlakyCategory:
    """
    Predict the root cause category based on feature values and SHAP importance.
    
    This is a rule-based approach for category prediction.
    """
    # Score each category based on features
    category_scores = {
        FlakyCategory.TIMING: 0.0,
        FlakyCategory.ORDER_DEPENDENT: 0.0,
        FlakyCategory.NETWORK: 0.0,
        FlakyCategory.CONCURRENCY: 0.0,
        FlakyCategory.RANDOMNESS: 0.0,
        FlakyCategory.RESOURCE_LEAK: 0.0,
        FlakyCategory.UNKNOWN: 0.0,
    }
    
    # Timing signals
    if feature_values.get('has_sleep', False):
        category_scores[FlakyCategory.TIMING] += 0.4
    if feature_values.get('has_time_dependency', False):
        category_scores[FlakyCategory.TIMING] += 0.3
    if feature_values.get('duration_cv', 0) > 0.3:
        category_scores[FlakyCategory.TIMING] += 0.2
    
    # Order dependence signals
    if feature_values.get('first_run_failure_rate', 0) > 0.3:
        category_scores[FlakyCategory.ORDER_DEPENDENT] += 0.4
    if feature_values.get('has_shared_state', False):
        category_scores[FlakyCategory.ORDER_DEPENDENT] += 0.3
    
    # Network signals
    if feature_values.get('has_network_call', False):
        category_scores[FlakyCategory.NETWORK] += 0.5
    
    # Concurrency signals
    if feature_values.get('has_concurrency', False):
        category_scores[FlakyCategory.CONCURRENCY] += 0.4
    if feature_values.get('has_async', False):
        category_scores[FlakyCategory.CONCURRENCY] += 0.2
    
    # Randomness signals
    if feature_values.get('has_random', False):
        category_scores[FlakyCategory.RANDOMNESS] += 0.5
    
    # Find the category with highest score
    max_score = max(category_scores.values())
    
    if max_score < 0.2:
        return FlakyCategory.UNKNOWN
    
    for category, score in category_scores.items():
        if score == max_score:
            return category
    
    return FlakyCategory.UNKNOWN
