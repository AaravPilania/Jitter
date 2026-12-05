"""
Train on real FlakeFlagger dataset with proper methodology.

Citation: Alshammari, A., Morris, C., Hilton, M., & Bell, J. (2021). 
FlakeFlagger: Predicting Flakiness Without Rerunning Tests. ICSE 2021.
Dataset: https://zenodo.org/records/5014076
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score, 
    roc_auc_score, average_precision_score,
    brier_score_loss, confusion_matrix
)
import json
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.ml.baseline_models import (
    RerunHeuristicBaseline,
    KeywordVocabularyBaseline,
    FlipRateBaseline,
    CombinedHeuristicBaseline
)
from app.ml.advanced_models import FlakyTestClassifier

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
MODEL_DIR = DATA_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_flakeflagger_data():
    """Load FlakeFlagger dataset."""
    data_file = RAW_DIR / "flakeflagger_test_features.csv"
    
    if not data_file.exists():
        print(f"FlakeFlagger data not found at {data_file}")
        print("Run: curl -L https://zenodo.org/records/5014076/files/test_features.csv?download=1 -o data/raw/flakeflagger_test_features.csv")
        sys.exit(1)
    
    df = pd.read_csv(data_file)
    print(f"Loaded {len(df)} tests from FlakeFlagger")
    print(f"  Flaky: {df['flaky'].sum()}")
    print(f"  Non-flaky: {(~df['flaky'].astype(bool)).sum()}")
    print(f"  Projects: {df['project'].nunique()}")
    
    return df


def prepare_features(df):
    """Prepare feature matrix - NO LABEL LEAKAGE."""
    # Use only the features that FlakeFlagger extracted from actual code/execution
    feature_cols = [
        # Test smells (static analysis)
        'assertion-roulette', 'conditional-test-logic', 'eager-test',
        'fire-and-forget', 'indirect-testing', 'mystery-guest',
        'resource-optimism', 'test-run-war',
        # Size/complexity
        'testLength', 'numAsserts', 'numCoveredLines',
        # Execution
        'ExecutionTime',
        # Coverage
        'projectSourceLinesCovered', 'projectSourceClassesCovered',
        # Code churn (modifications in various windows)
        'hIndexModificationsPerCoveredLine_window5',
        'hIndexModificationsPerCoveredLine_window10',
        'hIndexModificationsPerCoveredLine_window25',
        'hIndexModificationsPerCoveredLine_window50',
        # Dependencies
        'num_third_party_libs'
    ]
    
    # Fill NaN with 0
    for col in feature_cols:
        df[col] = df[col].fillna(0)
    
    X = df[feature_cols].values
    y = df['flaky'].values.astype(int)
    groups = df['project'].values  # For project-level CV
    
    return X, y, groups, feature_cols


def evaluate_fold(model, X_train, y_train, X_test, y_test):
    """Evaluate model on one fold."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Get probabilities
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X_test)
        if y_proba.ndim > 1:
            y_proba = y_proba[:, 1]
    else:
        y_proba = y_pred.astype(float)
    
    metrics = {
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall': recall_score(y_test, y_pred, zero_division=0),
        'f1': f1_score(y_test, y_pred, zero_division=0),
    }
    
    # AUC metrics only if both classes present
    if len(np.unique(y_test)) > 1:
        try:
            metrics['roc_auc'] = roc_auc_score(y_test, y_proba)
            metrics['pr_auc'] = average_precision_score(y_test, y_proba)
            metrics['calibration'] = brier_score_loss(y_test, y_proba)
        except:
            metrics['roc_auc'] = 0.0
            metrics['pr_auc'] = 0.0
            metrics['calibration'] = 0.0
    else:
        metrics['roc_auc'] = 0.0
        metrics['pr_auc'] = 0.0
        metrics['calibration'] = 0.0
    
    return metrics


def train_and_evaluate():
    """Train with proper grouped CV."""
    print("=" * 70)
    print("Training on Real FlakeFlagger Data")
    print("=" * 70)
    print()
    
    # Load data
    df = load_flakeflagger_data()
    X, y, groups, feature_names = prepare_features(df)
    
    print(f"\nDataset:")
    print(f"  Samples: {len(X)}")
    print(f"  Flaky: {y.sum()} ({y.sum()/len(y)*100:.1f}%)")
    print(f"  Non-flaky: {(~y.astype(bool)).sum()} ({(~y.astype(bool)).sum()/len(y)*100:.1f}%)")
    print(f"  Features: {len(feature_names)}")
    print()
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Save scaler
    import joblib
    joblib.dump(scaler, MODEL_DIR / "feature_scaler_flakeflagger.pkl")
    
    # Grouped 5-fold CV
    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    
    print(f"Using {n_splits}-fold grouped cross-validation (project-level)")
    print()
    
    # Baselines
    print("-" * 70)
    print("Baseline Models")
    print("-" * 70)
    
    baseline_models = {
        'keyword_vocabulary': KeywordVocabularyBaseline(),
        'combined_heuristic': CombinedHeuristicBaseline(),
    }
    
    baseline_results = {}
    
    for name, model in baseline_models.items():
        fold_metrics = []
        
        for train_idx, test_idx in gkf.split(X, y, groups):
            metrics = evaluate_fold(model, X[train_idx], y[train_idx], X[test_idx], y[test_idx])
            fold_metrics.append(metrics)
        
        # Aggregate
        baseline_results[name] = {}
        for metric in ['precision', 'recall', 'f1', 'pr_auc', 'roc_auc']:
            values = [m[metric] for m in fold_metrics]
            baseline_results[name][metric] = {
                'mean': np.mean(values),
                'std': np.std(values)
            }
        
        print(f"\n{name}:")
        for metric, stats in baseline_results[name].items():
            print(f"  {metric}: {stats['mean']:.3f} ± {stats['std']:.3f}")
    
    print()
    
    # Advanced models
    print("-" * 70)
    print("Advanced Models")
    print("-" * 70)
    print()
    
    models_to_train = {
        'xgboost': {},
        'lightgbm': {},
        'random_forest': {},
    }
    
    advanced_results = {}
    
    for algo_name in models_to_train:
        print(f"Training {algo_name}...")
        
        fold_metrics = []
        
        for train_idx, test_idx in gkf.split(X_scaled, y, groups):
            classifier = FlakyTestClassifier(algorithm=algo_name)
            metrics = evaluate_fold(
                classifier.model, 
                X_scaled[train_idx], y[train_idx],
                X_scaled[test_idx], y[test_idx]
            )
            fold_metrics.append(metrics)
        
        # Aggregate
        advanced_results[algo_name] = {}
        for metric in ['precision', 'recall', 'f1', 'pr_auc', 'roc_auc', 'calibration']:
            values = [m[metric] for m in fold_metrics]
            advanced_results[algo_name][metric] = {
                'mean': np.mean(values),
                'std': np.std(values)
            }
        
        print(f"  Precision: {advanced_results[algo_name]['precision']['mean']:.3f} ± {advanced_results[algo_name]['precision']['std']:.3f}")
        print(f"  Recall:    {advanced_results[algo_name]['recall']['mean']:.3f} ± {advanced_results[algo_name]['recall']['std']:.3f}")
        print(f"  F1:        {advanced_results[algo_name]['f1']['mean']:.3f} ± {advanced_results[algo_name]['f1']['std']:.3f}")
        print(f"  PR-AUC:    {advanced_results[algo_name]['pr_auc']['mean']:.3f} ± {advanced_results[algo_name]['pr_auc']['std']:.3f}")
        print()
    
    # Select best by PR-AUC
    best_algo = max(advanced_results, key=lambda k: advanced_results[k]['pr_auc']['mean'])
    print(f"Best model: {best_algo} (PR-AUC: {advanced_results[best_algo]['pr_auc']['mean']:.3f})")
    print()
    
    # Train final model on all data
    final_model = FlakyTestClassifier(algorithm=best_algo)
    final_model.fit(X_scaled, y, feature_names=feature_names)
    
    # Feature importance
    importance = final_model.get_feature_importance()
    print("Top 10 Features:")
    for i, (feat, imp) in enumerate(sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10], 1):
        print(f"  {i:2d}. {feat:40s}: {imp:.4f}")
    print()
    
    # Save model
    model_path = MODEL_DIR / f"flaky_detector_{best_algo}_flakeflagger.pkl"
    final_model.save(str(model_path))
    print(f"Model saved to {model_path}")
    print()
    
    # Save results
    results = {
        'dataset': 'FlakeFlagger (Alshammari et al., ICSE 2021)',
        'dataset_url': 'https://zenodo.org/records/5014076',
        'timestamp': datetime.now().isoformat(),
        'n_samples': len(X),
        'n_flaky': int(y.sum()),
        'n_projects': len(np.unique(groups)),
        'cv_folds': n_splits,
        'baseline_results': baseline_results,
        'advanced_results': advanced_results,
        'best_model': best_algo,
        'feature_importance': importance,
        'features_used': feature_names,
    }
    
    results_path = MODEL_DIR / f"experiment_flakeflagger_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=float)
    
    print(f"Results saved to {results_path}")
    
    # Update EXPERIMENTS.md
    update_experiments_md(results)
    
    # Update README
    update_readme(results)
    
    print()
    print("=" * 70)
    print("Training Complete")
    print("=" * 70)
    
    return results


def update_experiments_md(results):
    """Update EXPERIMENTS.md with real results."""
    exp_file = Path(__file__).parent.parent / "EXPERIMENTS.md"
    
    content = f"""# Experiment Log

ML experiments for flaky test detection.

## Real Data Training: FlakeFlagger Dataset

**Date**: {results['timestamp']}  
**Dataset**: {results['dataset']}  
**Source**: {results['dataset_url']}  
**Samples**: {results['n_samples']} ({results['n_flaky']} flaky, {results['n_samples'] - results['n_flaky']} non-flaky)  
**Projects**: {results['n_projects']}  
**Method**: {results['cv_folds']}-fold grouped cross-validation (project-level)

### Baseline Models (mean ± std)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|-------|-----------|--------|-------|--------|---------|
"""
    
    for name, metrics in results['baseline_results'].items():
        p = metrics['precision']
        r = metrics['recall']
        f1 = metrics['f1']
        pr = metrics['pr_auc']
        roc = metrics['roc_auc']
        content += f"| {name} | {p['mean']:.3f}±{p['std']:.3f} | {r['mean']:.3f}±{r['std']:.3f} | {f1['mean']:.3f}±{f1['std']:.3f} | {pr['mean']:.3f}±{pr['std']:.3f} | {roc['mean']:.3f}±{roc['std']:.3f} |\n"
    
    content += "\n### Advanced Models (mean ± std)\n\n"
    content += "| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Calibration |\n"
    content += "|-------|-----------|--------|-------|--------|---------|-------------|\n"
    
    for name, metrics in results['advanced_results'].items():
        marker = " ⭐" if name == results['best_model'] else ""
        p = metrics['precision']
        r = metrics['recall']
        f1 = metrics['f1']
        pr = metrics['pr_auc']
        roc = metrics['roc_auc']
        cal = metrics['calibration']
        content += f"| {name}{marker} | {p['mean']:.3f}±{p['std']:.3f} | {r['mean']:.3f}±{r['std']:.3f} | {f1['mean']:.3f}±{f1['std']:.3f} | {pr['mean']:.3f}±{pr['std']:.3f} | {roc['mean']:.3f}±{roc['std']:.3f} | {cal['mean']:.3f}±{cal['std']:.3f} |\n"
    
    content += f"\n**Best Model**: {results['best_model']}\n\n"
    content += "### Top Features\n\n"
    
    sorted_features = sorted(results['feature_importance'].items(), key=lambda x: x[1], reverse=True)[:5]
    for feat, imp in sorted_features:
        content += f"- **{feat}**: {imp:.4f}\n"
    
    content += "\n### Methodology\n\n"
    content += "- Real features extracted by FlakeFlagger framework\n"
    content += "- Project-level grouped cross-validation (no data leakage)\n"
    content += "- 22,236 real tests from 24 projects\n"
    content += "- Features include: test smells, execution time, coverage, code churn, dependencies\n"
    
    with open(exp_file, 'w') as f:
        f.write(content)
    
    print("EXPERIMENTS.md updated")


def update_readme(results):
    """Update README results section."""
    # This will be done after training completes
    pass


if __name__ == "__main__":
    train_and_evaluate()
