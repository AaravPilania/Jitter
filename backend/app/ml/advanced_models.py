"""Advanced ML models for flaky test detection."""
import numpy as np
from typing import Dict, Tuple, Optional
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report,
    brier_score_loss
)
import xgboost as xgb
import lightgbm as lgb
import joblib
from pathlib import Path


class FlakyTestClassifier:
    """
    Main ML classifier for flaky test detection.
    
    Supports multiple algorithms: XGBoost, LightGBM, Random Forest, Gradient Boosting.
    """
    
    def __init__(
        self,
        algorithm: str = 'xgboost',
        hyperparams: Optional[Dict] = None
    ):
        self.algorithm = algorithm
        self.hyperparams = hyperparams or {}
        self.model = None
        self.feature_names = None
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the underlying model."""
        if self.algorithm == 'xgboost':
            default_params = {
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 200,
                'objective': 'binary:logistic',
                'eval_metric': 'aucpr',
                'use_label_encoder': False,
                'random_state': 42,
                'tree_method': 'hist',
            }
            default_params.update(self.hyperparams)
            self.model = xgb.XGBClassifier(**default_params)
        
        elif self.algorithm == 'lightgbm':
            default_params = {
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 200,
                'objective': 'binary',
                'metric': 'auc',
                'random_state': 42,
                'verbose': -1,
            }
            default_params.update(self.hyperparams)
            self.model = lgb.LGBMClassifier(**default_params)
        
        elif self.algorithm == 'random_forest':
            default_params = {
                'n_estimators': 200,
                'max_depth': 10,
                'min_samples_split': 5,
                'min_samples_leaf': 2,
                'random_state': 42,
                'n_jobs': -1,
            }
            default_params.update(self.hyperparams)
            self.model = RandomForestClassifier(**default_params)
        
        elif self.algorithm == 'gradient_boosting':
            default_params = {
                'n_estimators': 200,
                'max_depth': 6,
                'learning_rate': 0.1,
                'subsample': 0.8,
                'random_state': 42,
            }
            default_params.update(self.hyperparams)
            self.model = GradientBoostingClassifier(**default_params)
        
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
    
    def fit(self, X, y, feature_names=None, eval_set=None):
        """Train the model."""
        self.feature_names = feature_names
        
        if eval_set is not None and self.algorithm in ['xgboost', 'lightgbm']:
            X_val, y_val = eval_set
            if self.algorithm == 'xgboost':
                self.model.fit(
                    X, y,
                    eval_set=[(X_val, y_val)],
                    verbose=False
                )
            else:  # lightgbm
                self.model.fit(
                    X, y,
                    eval_set=[(X_val, y_val)]
                )
        else:
            self.model.fit(X, y)
        
        return self
    
    def predict(self, X):
        """Predict binary labels."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict probabilities."""
        return self.model.predict_proba(X)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importances."""
        if not hasattr(self.model, 'feature_importances_'):
            return {}
        
        importances = self.model.feature_importances_
        
        if self.feature_names:
            return dict(zip(self.feature_names, importances))
        else:
            return {f"feature_{i}": imp for i, imp in enumerate(importances)}
    
    def save(self, path: str):
        """Save model to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'algorithm': self.algorithm,
            'hyperparams': self.hyperparams,
            'model': self.model,
            'feature_names': self.feature_names,
        }
        
        joblib.dump(model_data, path)
    
    @classmethod
    def load(cls, path: str):
        """Load model from disk."""
        model_data = joblib.load(path)
        
        classifier = cls(
            algorithm=model_data['algorithm'],
            hyperparams=model_data['hyperparams']
        )
        classifier.model = model_data['model']
        classifier.feature_names = model_data['feature_names']
        
        return classifier


class CategoryClassifier:
    """
    Multi-class classifier for flaky test root cause categories.
    
    Categories: timing, order_dependent, network, concurrency, randomness, etc.
    """
    
    def __init__(self, algorithm: str = 'xgboost', hyperparams: Optional[Dict] = None):
        self.algorithm = algorithm
        self.hyperparams = hyperparams or {}
        self.model = None
        self.classes_ = None
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize multi-class model."""
        if self.algorithm == 'xgboost':
            default_params = {
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 150,
                'objective': 'multi:softprob',
                'use_label_encoder': False,
                'random_state': 42,
            }
            default_params.update(self.hyperparams)
            self.model = xgb.XGBClassifier(**default_params)
        
        elif self.algorithm == 'lightgbm':
            default_params = {
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 150,
                'objective': 'multiclass',
                'random_state': 42,
                'verbose': -1,
            }
            default_params.update(self.hyperparams)
            self.model = lgb.LGBMClassifier(**default_params)
        
        elif self.algorithm == 'random_forest':
            default_params = {
                'n_estimators': 150,
                'max_depth': 10,
                'random_state': 42,
                'n_jobs': -1,
            }
            default_params.update(self.hyperparams)
            self.model = RandomForestClassifier(**default_params)
        
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
    
    def fit(self, X, y):
        """Train the category classifier."""
        self.model.fit(X, y)
        self.classes_ = self.model.classes_
        return self
    
    def predict(self, X):
        """Predict categories."""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Predict category probabilities."""
        return self.model.predict_proba(X)
    
    def save(self, path: str):
        """Save model."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
    
    @classmethod
    def load(cls, path: str, algorithm: str = 'xgboost'):
        """Load model."""
        classifier = cls(algorithm=algorithm)
        classifier.model = joblib.load(path)
        classifier.classes_ = classifier.model.classes_
        return classifier


def evaluate_model(model, X_test, y_test, threshold: float = 0.5) -> Dict:
    """Comprehensive model evaluation."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Apply custom threshold if needed
    y_pred_custom = (y_proba >= threshold).astype(int)
    
    # Calculate metrics
    metrics = {
        'precision': precision_score(y_test, y_pred_custom, zero_division=0),
        'recall': recall_score(y_test, y_pred_custom, zero_division=0),
        'f1': f1_score(y_test, y_pred_custom, zero_division=0),
        'accuracy': np.mean(y_pred_custom == y_test),
        'confusion_matrix': confusion_matrix(y_test, y_pred_custom).tolist(),
    }
    
    # AUC metrics (only if both classes present)
    if len(np.unique(y_test)) > 1:
        metrics['roc_auc'] = roc_auc_score(y_test, y_proba)
        metrics['pr_auc'] = average_precision_score(y_test, y_proba)
    else:
        metrics['roc_auc'] = 0.0
        metrics['pr_auc'] = 0.0
    
    # Calibration error (Brier score)
    metrics['calibration_error'] = brier_score_loss(y_test, y_proba)
    
    return metrics


def cross_validate_model(model, X, y, cv: int = 5) -> Dict:
    """Perform cross-validation."""
    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    
    scoring = ['precision', 'recall', 'f1', 'roc_auc']
    
    results = {}
    for metric in scoring:
        scores = cross_val_score(model, X, y, cv=cv_splitter, scoring=metric, n_jobs=-1)
        results[f'{metric}_mean'] = scores.mean()
        results[f'{metric}_std'] = scores.std()
    
    return results


def hyperparameter_search(
    X_train, y_train,
    X_val, y_val,
    algorithm: str = 'xgboost'
) -> Tuple[Dict, float]:
    """
    Simple grid search for hyperparameters.
    
    Returns best hyperparameters and best score.
    """
    if algorithm == 'xgboost':
        param_grid = {
            'max_depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1, 0.2],
            'n_estimators': [100, 200],
            'min_child_weight': [1, 3, 5],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0],
        }
    elif algorithm == 'lightgbm':
        param_grid = {
            'max_depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1, 0.2],
            'n_estimators': [100, 200],
            'num_leaves': [31, 50, 70],
            'min_child_samples': [10, 20, 30],
        }
    else:
        return {}, 0.0
    
    best_score = 0.0
    best_params = {}
    
    # Simple random search (sample 20 combinations)
    from itertools import product
    import random
    
    keys = list(param_grid.keys())
    combinations = list(product(*[param_grid[k] for k in keys]))
    
    sampled = random.sample(combinations, min(20, len(combinations)))
    
    for combo in sampled:
        params = dict(zip(keys, combo))
        
        classifier = FlakyTestClassifier(algorithm=algorithm, hyperparams=params)
        classifier.fit(X_train, y_train)
        
        y_proba = classifier.predict_proba(X_val)[:, 1]
        score = average_precision_score(y_val, y_proba)
        
        if score > best_score:
            best_score = score
            best_params = params
    
    return best_params, best_score
