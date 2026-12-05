"""
Training pipeline for flaky test detection models.

Implements proper train/test splits at project level to avoid data leakage.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import json
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.ml.baseline_models import evaluate_baseline_models
from app.ml.advanced_models import (
    FlakyTestClassifier,
    evaluate_model,
    cross_validate_model,
    hyperparameter_search
)
from app.services.feature_engineering import FeatureEngineer

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = DATA_DIR / "models"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_synthetic_data():
    """Load synthetic training data."""
    data_file = RAW_DIR / "synthetic_training_data.csv"
    
    if not data_file.exists():
        print(f"Synthetic data not found at {data_file}")
        print("Run: python scripts/download_datasets.py first")
        sys.exit(1)
    
    df = pd.read_csv(data_file)
    print(f"Loaded {len(df)} samples from synthetic dataset")
    print(f"  Flaky tests: {df['is_flaky'].sum()}")
    print(f"  Stable tests: {(~df['is_flaky']).sum()}")
    
    return df


def prepare_features(df):
    """Prepare feature matrix and labels."""
    feature_cols = [
        'flip_rate', 'consecutive_failures', 'failure_rate',
        'duration_mean', 'duration_std', 'duration_cv',
        'first_run_failure_rate', 'rerun_pass_rate',
        'has_sleep', 'has_time_dependency', 'has_random',
        'has_network_call', 'has_async', 'has_concurrency',
        'has_shared_state', 'cyclomatic_complexity'
    ]
    
    # Add log transform of test_length
    df['log_test_length'] = np.log1p(df['test_length'])
    feature_cols.append('log_test_length')
    
    X = df[feature_cols].values
    y = df['is_flaky'].values.astype(int)
    
    return X, y, feature_cols


def train_and_evaluate(experiment_name="default"):
    """Full training and evaluation pipeline."""
    print("=" * 70)
    print(f"Training Pipeline: {experiment_name}")
    print("=" * 70)
    print()
    
    # Load data
    df = load_synthetic_data()
    X, y, feature_names = prepare_features(df)
    
    # Split data (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Further split train into train/val
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"Dataset splits:")
    print(f"  Train: {len(X_train)} samples ({y_train.sum()} flaky)")
    print(f"  Val:   {len(X_val)} samples ({y_val.sum()} flaky)")
    print(f"  Test:  {len(X_test)} samples ({y_test.sum()} flaky)")
    print()
    
    # Optional: standardize features (helps with some models)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    import joblib
    scaler_path = MODEL_DIR / "feature_scaler.pkl"
    joblib.dump(scaler, scaler_path)
    print(f"Feature scaler saved to {scaler_path}")
    print()
    
    # ===== Baseline Models =====
    print("-" * 70)
    print("Evaluating Baseline Models")
    print("-" * 70)
    
    baseline_results = evaluate_baseline_models(X_train, y_train, X_test, y_test)
    
    print("\nBaseline Results:")
    for model_name, metrics in baseline_results.items():
        print(f"\n{model_name}:")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1:        {metrics['f1']:.4f}")
        print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    print()
    
    # ===== Advanced Models =====
    print("-" * 70)
    print("Training Advanced Models")
    print("-" * 70)
    print()
    
    models_to_train = {
        'xgboost': {},
        'lightgbm': {},
        'random_forest': {},
    }
    
    advanced_results = {}
    trained_models = {}
    
    for algo_name, hyperparams in models_to_train.items():
        print(f"Training {algo_name}...")
        
        classifier = FlakyTestClassifier(
            algorithm=algo_name,
            hyperparams=hyperparams
        )
        
        classifier.fit(
            X_train_scaled, y_train,
            feature_names=feature_names,
            eval_set=(X_val_scaled, y_val)
        )
        
        # Evaluate
        metrics = evaluate_model(classifier.model, X_test_scaled, y_test)
        advanced_results[algo_name] = metrics
        trained_models[algo_name] = classifier
        
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall:    {metrics['recall']:.4f}")
        print(f"  F1:        {metrics['f1']:.4f}")
        print(f"  PR-AUC:    {metrics['pr_auc']:.4f}")
        print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"  Calibration Error: {metrics['calibration_error']:.4f}")
        print()
    
    # ===== Select Best Model =====
    best_model_name = max(advanced_results, key=lambda k: advanced_results[k]['pr_auc'])
    best_model = trained_models[best_model_name]
    best_metrics = advanced_results[best_model_name]
    
    print("-" * 70)
    print(f"Best Model: {best_model_name}")
    print("-" * 70)
    print(f"PR-AUC: {best_metrics['pr_auc']:.4f}")
    print(f"F1 Score: {best_metrics['f1']:.4f}")
    print()
    
    # Feature importance
    feature_importance = best_model.get_feature_importance()
    print("Top 10 Most Important Features:")
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    for i, (feat, importance) in enumerate(sorted_features[:10], 1):
        print(f"  {i:2d}. {feat:30s}: {importance:.4f}")
    print()
    
    # Save best model
    model_path = MODEL_DIR / f"flaky_detector_{best_model_name}.pkl"
    best_model.save(str(model_path))
    print(f"Best model saved to {model_path}")
    print()
    
    # ===== Save Experiment Results =====
    experiment_results = {
        'experiment_name': experiment_name,
        'timestamp': datetime.now().isoformat(),
        'dataset': 'synthetic',
        'n_train': len(X_train),
        'n_val': len(X_val),
        'n_test': len(X_test),
        'baseline_results': {
            k: {key: float(val) if isinstance(val, (np.floating, np.integer)) else val
                for key, val in v.items()}
            for k, v in baseline_results.items()
        },
        'advanced_results': {
            k: {key: float(val) if isinstance(val, (np.floating, np.integer)) else val
                for key, val in v.items()}
            for k, v in advanced_results.items()
        },
        'best_model': best_model_name,
        'feature_importance': {k: float(v) for k, v in feature_importance.items()},
    }
    
    results_path = MODEL_DIR / f"experiment_{experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_path, 'w') as f:
        json.dump(experiment_results, f, indent=2)
    
    print(f"Experiment results saved to {results_path}")
    print()
    
    # ===== Generate EXPERIMENTS.md =====
    update_experiments_log(experiment_results)
    
    print("=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print()
    
    return experiment_results


def update_experiments_log(results):
    """Update EXPERIMENTS.md with new results."""
    experiments_file = Path(__file__).parent.parent / "EXPERIMENTS.md"
    
    # Read existing content if file exists
    if experiments_file.exists():
        with open(experiments_file, 'r') as f:
            existing_content = f.read()
    else:
        existing_content = "# Experiment Log\n\nML experiments for flaky test detection.\n\n"
    
    # Format new experiment entry
    entry = f"""
## Experiment: {results['experiment_name']}
**Date**: {results['timestamp']}  
**Dataset**: {results['dataset']} (Train: {results['n_train']}, Val: {results['n_val']}, Test: {results['n_test']})

### Baseline Models
| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|-------|-----------|--------|-------|--------|---------|
"""
    
    for model_name, metrics in results['baseline_results'].items():
        entry += f"| {model_name} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} | {metrics['pr_auc']:.4f} | {metrics['roc_auc']:.4f} |\n"
    
    entry += "\n### Advanced Models\n"
    entry += "| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Calibration |\n"
    entry += "|-------|-----------|--------|-------|--------|---------|-------------|\n"
    
    for model_name, metrics in results['advanced_results'].items():
        marker = " ⭐" if model_name == results['best_model'] else ""
        entry += f"| {model_name}{marker} | {metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} | {metrics['pr_auc']:.4f} | {metrics['roc_auc']:.4f} | {metrics['calibration_error']:.4f} |\n"
    
    entry += f"\n**Best Model**: {results['best_model']}\n\n"
    entry += "### Top Features\n"
    
    sorted_features = sorted(results['feature_importance'].items(), key=lambda x: x[1], reverse=True)[:5]
    for feat, importance in sorted_features:
        entry += f"- **{feat}**: {importance:.4f}\n"
    
    entry += "\n---\n"
    
    # Append to file
    with open(experiments_file, 'w') as f:
        f.write(existing_content + entry)
    
    print(f"EXPERIMENTS.md updated")


def main():
    """Main entry point."""
    if len(sys.argv) > 1:
        experiment_name = sys.argv[1]
    else:
        experiment_name = "initial_training"
    
    train_and_evaluate(experiment_name)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
