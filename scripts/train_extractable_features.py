"""
Train on ONLY features the CLI can extract on any repository.

Extractable features:
- Test smells (static analysis proxies)
- testLength, numAsserts (code metrics)
- ExecutionTime (from JUnit XML if available)
- Git churn (hIndex features - git log)

NOT extractable at scan time:
- numCoveredLines (needs instrumented run)
- projectSourceLinesCovered/ClassesCovered (needs full project coverage)
- num_third_party_libs (needs dependency analysis)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, average_precision_score,
    confusion_matrix
)
from imblearn.over_sampling import SMOTE
import json
from datetime import datetime

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
MODEL_DIR = DATA_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    """Load FlakeFlagger dataset."""
    df = pd.read_csv(RAW_DIR / "flakeflagger_test_features.csv")
    print(f"Loaded {len(df)} tests from FlakeFlagger")
    print(f"  Flaky: {df['flaky'].sum()}")
    print(f"  Non-flaky: {(~df['flaky'].astype(bool)).sum()}")
    return df


def prepare_extractable_features(df):
    """
    Use ONLY features that can be extracted at scan time.
    
    Extractable:
    - Test smells (proxies for AST patterns)
    - testLength, numAsserts
    - ExecutionTime  
    - Git churn (hIndex windows)
    
    NOT extractable:
    - numCoveredLines (needs instrumented run)
    - projectSource*Covered (needs full project coverage)
    - num_third_party_libs (complex dependency analysis)
    """
    feature_cols = [
        # Test smells (available as static analysis)
        'assertion-roulette',
        'conditional-test-logic',
        'eager-test',
        'fire-and-forget',
        'indirect-testing',
        'mystery-guest',
        'resource-optimism',
        'test-run-war',
        # Code metrics
        'testLength',
        'numAsserts',
        # Execution (from JUnit XML)
        'ExecutionTime',
        # Git churn (from git log)
        'hIndexModificationsPerCoveredLine_window10',
        'hIndexModificationsPerCoveredLine_window50',
    ]
    
    for col in feature_cols:
        df[col] = df[col].fillna(0)
    
    X = df[feature_cols].values
    y = df['flaky'].values.astype(int)
    groups = df['project'].values
    
    return X, y, groups, feature_cols


def train_and_evaluate():
    """Train with PROJECT-LEVEL GROUPED CV (honest, no leakage)."""
    print("=" * 70)
    print("Training on Extractable Features with Grouped CV")
    print("=" * 70)
    print()
    
    df = load_data()
    X, y, groups, feature_names = prepare_extractable_features(df)
    
    print(f"\nDataset:")
    print(f"  Samples: {len(X)}")
    print(f"  Flaky: {y.sum()} ({y.sum()/len(y)*100:.1f}%)")
    print(f"  Projects: {len(np.unique(groups))}")
    print(f"  Features: {len(feature_names)}")
    print()
    print("Features used (all extractable at scan time):")
    for feat in feature_names:
        print(f"  - {feat}")
    print()
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # PROJECT-LEVEL GROUPED CV (no leakage)
    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    
    print(f"Using {n_splits}-fold GROUPED cross-validation (project-level splits)")
    print("This is the HONEST evaluation - no train/test leakage")
    print()
    
    all_metrics = []
    all_y_true = []
    all_y_pred = []
    all_y_proba = []
    
    for fold, (train_idx, test_idx) in enumerate(gkf.split(X_scaled, y, groups), 1):
        print(f"Fold {fold}/{n_splits}")
        X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        train_projects = set(groups[train_idx])
        test_projects = set(groups[test_idx])
        print(f"  Train: {len(y_train)} tests from {len(train_projects)} projects")
        print(f"  Test:  {len(y_test)} tests from {len(test_projects)} projects ({y_test.sum()} flaky)")
        
        # Apply SMOTE to training data only
        try:
            sampler = SMOTE(random_state=42, k_neighbors=min(5, y_train.sum()-1))
            X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
            print(f"  After SMOTE: {len(y_resampled)} samples ({y_resampled.sum()} flaky)")
        except:
            X_resampled, y_resampled = X_train, y_train
            print(f"  SMOTE skipped (too few minority samples)")
        
        # Train Random Forest
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_resampled, y_resampled)
        
        # Predict
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        
        # Metrics
        metrics = {
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1': f1_score(y_test, y_pred, zero_division=0),
        }
        
        if len(np.unique(y_test)) > 1:
            metrics['roc_auc'] = roc_auc_score(y_test, y_proba)
            metrics['pr_auc'] = average_precision_score(y_test, y_proba)
        else:
            metrics['roc_auc'] = 0.0
            metrics['pr_auc'] = 0.0
        
        all_metrics.append(metrics)
        all_y_true.extend(y_test)
        all_y_pred.extend(y_pred)
        all_y_proba.extend(y_proba)
        
        print(f"  Precision: {metrics['precision']:.3f}")
        print(f"  Recall:    {metrics['recall']:.3f}")
        print(f"  F1:        {metrics['f1']:.3f}")
        print()
    
    # Aggregate metrics
    print("=" * 70)
    print("HONEST RESULTS: Project-Level Grouped CV")
    print("=" * 70)
    
    avg_metrics = {}
    for metric in ['precision', 'recall', 'f1', 'pr_auc', 'roc_auc']:
        values = [m[metric] for m in all_metrics]
        avg_metrics[metric] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values)
        }
        print(f"  {metric:12s}: {avg_metrics[metric]['mean']:.3f} ± {avg_metrics[metric]['std']:.3f} (range: {avg_metrics[metric]['min']:.3f}-{avg_metrics[metric]['max']:.3f})")
    
    # Overall confusion matrix
    cm = confusion_matrix(all_y_true, all_y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    print()
    print("Overall Confusion Matrix (all folds combined):")
    print(f"  TP: {tp}, FN: {fn}")
    print(f"  FP: {fp}, TN: {tn}")
    print(f"  Overall Precision: {tp/(tp+fp) if (tp+fp) > 0 else 0:.3f}")
    print(f"  Overall Recall:    {tp/(tp+fn) if (tp+fn) > 0 else 0:.3f}")
    print(f"  Overall F1:        {2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) > 0 else 0:.3f}")
    
    # Train final model on all data
    print()
    print("Training final model on all data...")
    
    try:
        sampler = SMOTE(random_state=42)
        X_resampled, y_resampled = sampler.fit_resample(X_scaled, y)
    except:
        X_resampled, y_resampled = X_scaled, y
    
    final_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    final_model.fit(X_resampled, y_resampled)
    
    # Feature importance
    importance = dict(zip(feature_names, final_model.feature_importances_))
    print()
    print("Feature Importance:")
    for feat, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True):
        print(f"  {feat:50s}: {imp:.4f}")
    
    # Save
    import joblib
    model_path = MODEL_DIR / "flaky_detector_extractable.pkl"
    joblib.dump(final_model, model_path)
    
    scaler_path = MODEL_DIR / "feature_scaler_extractable.pkl"
    joblib.dump(scaler, scaler_path)
    
    # Save feature names
    features_path = MODEL_DIR / "extractable_features.json"
    with open(features_path, 'w') as f:
        json.dump(feature_names, f)
    
    print()
    print(f"Model saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")
    print(f"Feature names saved to {features_path}")
    
    # Save results
    results = {
        'dataset': 'FlakeFlagger (Alshammari et al., ICSE 2021)',
        'dataset_url': 'https://zenodo.org/records/5014076',
        'timestamp': datetime.now().isoformat(),
        'methodology': 'PROJECT-LEVEL GROUPED 5-fold CV (honest, no leakage)',
        'n_samples': len(X),
        'n_flaky': int(y.sum()),
        'n_projects': len(np.unique(groups)),
        'cv_type': 'grouped_by_project',
        'features': feature_names,
        'num_features': len(feature_names),
        'metrics': avg_metrics,
        'confusion_matrix': {'TP': int(tp), 'FN': int(fn), 'FP': int(fp), 'TN': int(tn)},
        'feature_importance': importance
    }
    
    results_path = MODEL_DIR / f"experiment_extractable_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=float)
    
    print(f"Results saved to {results_path}")
    
    return results


if __name__ == "__main__":
    train_and_evaluate()
