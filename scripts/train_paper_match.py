"""
Train matching FlakeFlagger paper methodology exactly.

Paper methodology (Section V-B):
- Random shuffled k-fold CV (NOT grouped by project)
- SMOTE + random undersampling on training folds
- Random Forest classifier
- 5-fold CV

Paper results:
- Precision: 60%
- Recall: 74%
- F1: 66%
- AUC: 86%
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, average_precision_score,
    confusion_matrix
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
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


def prepare_features(df):
    """Prepare features matching paper."""
    feature_cols = [
        'assertion-roulette', 'conditional-test-logic', 'eager-test',
        'fire-and-forget', 'indirect-testing', 'mystery-guest',
        'resource-optimism', 'test-run-war',
        'testLength', 'numAsserts', 'numCoveredLines',
        'ExecutionTime',
        'projectSourceLinesCovered', 'projectSourceClassesCovered',
        'hIndexModificationsPerCoveredLine_window5',
        'hIndexModificationsPerCoveredLine_window10',
        'hIndexModificationsPerCoveredLine_window25',
        'hIndexModificationsPerCoveredLine_window50',
        'num_third_party_libs'
    ]
    
    for col in feature_cols:
        df[col] = df[col].fillna(0)
    
    X = df[feature_cols].values
    y = df['flaky'].values.astype(int)
    
    return X, y, feature_cols


def create_sampler():
    """SMOTE + undersampling pipeline."""
    return ImbPipeline([
        ('smote', SMOTE(random_state=42)),
        ('undersample', RandomUnderSampler(random_state=42))
    ])


def train_and_evaluate():
    """Train with paper methodology."""
    print("=" * 70)
    print("Training with FlakeFlagger Paper Methodology")
    print("=" * 70)
    print()
    
    df = load_data()
    X, y, feature_names = prepare_features(df)
    
    print(f"\nDataset:")
    print(f"  Samples: {len(X)}")
    print(f"  Flaky: {y.sum()} ({y.sum()/len(y)*100:.1f}%)")
    print(f"  Features: {len(feature_names)}")
    print()
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Random stratified k-fold (like paper)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    print("Using 5-fold stratified CV (random splits, like paper)")
    print()
    
    all_metrics = []
    all_y_true = []
    all_y_pred = []
    all_y_proba = []
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(X_scaled, y), 1):
        print(f"Fold {fold}/5")
        X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        print(f"  Train: {len(y_train)} ({y_train.sum()} flaky)")
        print(f"  Test: {len(y_test)} ({y_test.sum()} flaky)")
        
        # Apply SMOTE + undersampling
        sampler = create_sampler()
        X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
        print(f"  After sampling: {len(y_resampled)} ({y_resampled.sum()} flaky)")
        
        # Train Random Forest (like paper)
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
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
        print(f"  ROC-AUC:   {metrics['roc_auc']:.3f}")
        print()
    
    # Aggregate metrics
    print("=" * 70)
    print("Aggregate Results (mean ± std)")
    print("=" * 70)
    
    avg_metrics = {}
    for metric in ['precision', 'recall', 'f1', 'pr_auc', 'roc_auc']:
        values = [m[metric] for m in all_metrics]
        avg_metrics[metric] = {
            'mean': np.mean(values),
            'std': np.std(values)
        }
        print(f"  {metric:12s}: {avg_metrics[metric]['mean']:.3f} ± {avg_metrics[metric]['std']:.3f}")
    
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
    
    # Compare to paper
    print()
    print("=" * 70)
    print("Comparison to FlakeFlagger Paper (Table III)")
    print("=" * 70)
    print()
    print("Paper metrics (FlakeFlagger, random CV):")
    print("  TP: 599, FN: 209")
    print("  FP: 406, TN: 20,520")
    print("  Precision: 0.60")
    print("  Recall:    0.74")
    print("  F1:        0.66")
    print("  AUC:       0.86")
    print()
    print("Our metrics (same methodology):")
    print(f"  TP: {tp}, FN: {fn}")
    print(f"  FP: {fp}, TN: {tn}")
    print(f"  Precision: {tp/(tp+fp) if (tp+fp) > 0 else 0:.2f}")
    print(f"  Recall:    {tp/(tp+fn) if (tp+fn) > 0 else 0:.2f}")
    print(f"  F1:        {2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) > 0 else 0:.2f}")
    print(f"  AUC:       {avg_metrics['roc_auc']['mean']:.2f}")
    
    # Train final model
    print()
    print("Training final model on all data...")
    sampler = create_sampler()
    X_resampled, y_resampled = sampler.fit_resample(X_scaled, y)
    
    final_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    final_model.fit(X_resampled, y_resampled)
    
    # Feature importance
    importance = dict(zip(feature_names, final_model.feature_importances_))
    print()
    print("Top 10 Features:")
    for i, (feat, imp) in enumerate(sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10], 1):
        print(f"  {i:2d}. {feat:40s}: {imp:.4f}")
    
    # Save
    import joblib
    model_path = MODEL_DIR / "flaky_detector_rf_paper_match.pkl"
    joblib.dump(final_model, model_path)
    
    scaler_path = MODEL_DIR / "feature_scaler_paper_match.pkl"
    joblib.dump(scaler, scaler_path)
    
    print()
    print(f"Model saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")
    
    # Save results
    results = {
        'dataset': 'FlakeFlagger (Alshammari et al., ICSE 2021)',
        'dataset_url': 'https://zenodo.org/records/5014076',
        'timestamp': datetime.now().isoformat(),
        'methodology': 'Random stratified 5-fold CV + SMOTE + RandomForestClassifier (matching paper)',
        'n_samples': len(X),
        'n_flaky': int(y.sum()),
        'cv_type': 'stratified_random',
        'metrics': avg_metrics,
        'confusion_matrix': {'TP': int(tp), 'FN': int(fn), 'FP': int(fp), 'TN': int(tn)},
        'paper_comparison': {
            'paper': {'precision': 0.60, 'recall': 0.74, 'f1': 0.66, 'auc': 0.86},
            'ours': {
                'precision': float(tp/(tp+fp) if (tp+fp) > 0 else 0),
                'recall': float(tp/(tp+fn) if (tp+fn) > 0 else 0),
                'f1': float(2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) > 0 else 0),
                'auc': float(avg_metrics['roc_auc']['mean'])
            }
        },
        'features': feature_names,
        'feature_importance': importance
    }
    
    results_path = MODEL_DIR / f"experiment_paper_match_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=float)
    
    print(f"Results saved to {results_path}")
    
    return results


if __name__ == "__main__":
    train_and_evaluate()
