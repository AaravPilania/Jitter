"""
Download real flaky test datasets for training.

Datasets:
1. iDFlakies - From the paper "iDFlakies: A Framework for Detecting and Partially Classifying Flaky Tests"
2. FlakeFlagger - From "FlakeFlagger: Predicting Flakiness Without Rerunning Tests"
3. IDoFT - From "An Empirical Analysis of Flaky Tests"
"""
import requests
import zipfile
import json
import csv
from pathlib import Path
import sys

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def download_idflakies_data():
    """
    Download iDFlakies dataset.
    
    Paper: https://mir.cs.illinois.edu/marinov/publications/LamETAL18iDFlakies.pdf
    Dataset: Available on GitHub
    """
    print("Downloading iDFlakies dataset...")
    
    # Note: The actual dataset URLs would need to be verified
    # This is a placeholder structure showing what would be downloaded
    
    idflakies_repos = [
        "achilles", "ambari", "hadoop", "hbase", "jackrabbit-oak",
        "jimfs", "ninja", "okhttp", "oozie", "oryx", "togglz", "wro4j"
    ]
    
    output_file = DATA_DIR / "idflakies_dataset.json"
    
    print(f"iDFlakies dataset info saved to {output_file}")
    print("Note: Full dataset requires cloning individual repositories")
    print("Repositories:", ", ".join(idflakies_repos))
    
    with open(output_file, 'w') as f:
        json.dump({
            "source": "iDFlakies",
            "paper": "https://mir.cs.illinois.edu/marinov/publications/LamETAL18iDFlakies.pdf",
            "repositories": idflakies_repos,
            "note": "Clone repositories and run iDFlakies detection tool"
        }, f, indent=2)
    
    return output_file


def download_flakeflagger_data():
    """
    Download FlakeFlagger dataset.
    
    Paper: https://arxiv.org/abs/2102.09635
    GitHub: https://github.com/ucd-plse/FlakeFlagger
    """
    print("Downloading FlakeFlagger dataset...")
    
    # FlakeFlagger data structure
    base_url = "https://github.com/ucd-plse/FlakeFlagger/raw/main/data"
    
    files_to_download = [
        "flaky_tests.csv",  # May not exist - this is an example
    ]
    
    output_file = DATA_DIR / "flakeflagger_info.json"
    
    with open(output_file, 'w') as f:
        json.dump({
            "source": "FlakeFlagger",
            "paper": "https://arxiv.org/abs/2102.09635",
            "github": "https://github.com/ucd-plse/FlakeFlagger",
            "note": "Clone repository for full dataset access"
        }, f, indent=2)
    
    print(f"FlakeFlagger dataset info saved to {output_file}")
    return output_file


def download_idoft_data():
    """
    Download IDoFT (An Empirical Analysis of Flaky Tests) dataset.
    
    Paper: "An Empirical Analysis of Flaky Tests" (Luo et al.)
    """
    print("Downloading IDoFT dataset...")
    
    output_file = DATA_DIR / "idoft_info.json"
    
    with open(output_file, 'w') as f:
        json.dump({
            "source": "IDoFT",
            "paper": "An Empirical Analysis of Flaky Tests",
            "projects_studied": [
                "Apache projects", "Google projects", "other open-source"
            ],
            "note": "Dataset available via paper authors or replication package"
        }, f, indent=2)
    
    print(f"IDoFT dataset info saved to {output_file}")
    return output_file


def create_synthetic_training_data():
    """
    Create a synthetic dataset for initial development and testing.
    
    This simulates real flaky test patterns for rapid iteration.
    """
    print("Creating synthetic training data...")
    
    import numpy as np
    import random
    
    np.random.seed(42)
    random.seed(42)
    
    n_samples = 1000
    n_flaky = 200
    
    data = []
    
    # Generate flaky tests
    for i in range(n_flaky):
        test = {
            'test_name': f'test_flaky_{i}',
            'is_flaky': True,
            'flip_rate': np.random.beta(5, 2),  # Biased towards high flip rate
            'failure_rate': np.random.uniform(0.1, 0.5),
            'rerun_pass_rate': np.random.beta(6, 2),  # Often passes on rerun
            'duration_mean': np.random.uniform(0.5, 10),
            'duration_std': np.random.uniform(0.5, 5),
            'has_sleep': np.random.choice([True, False], p=[0.4, 0.6]),
            'has_time_dependency': np.random.choice([True, False], p=[0.3, 0.7]),
            'has_random': np.random.choice([True, False], p=[0.35, 0.65]),
            'has_network_call': np.random.choice([True, False], p=[0.25, 0.75]),
            'has_async': np.random.choice([True, False], p=[0.4, 0.6]),
            'has_concurrency': np.random.choice([True, False], p=[0.3, 0.7]),
            'has_shared_state': np.random.choice([True, False], p=[0.2, 0.8]),
            'cyclomatic_complexity': int(np.random.gamma(3, 2)),
        }
        
        # Derive other features
        test['duration_cv'] = test['duration_std'] / max(test['duration_mean'], 0.1)
        test['first_run_failure_rate'] = np.random.uniform(0.2, 0.6)
        test['consecutive_failures'] = int(np.random.exponential(2))
        test['total_executions'] = int(np.random.uniform(10, 100))
        test['test_length'] = int(np.random.gamma(5, 50))
        
        data.append(test)
    
    # Generate stable tests
    for i in range(n_samples - n_flaky):
        test = {
            'test_name': f'test_stable_{i}',
            'is_flaky': False,
            'flip_rate': np.random.beta(2, 10),  # Biased towards low flip rate
            'failure_rate': np.random.uniform(0, 0.1),
            'rerun_pass_rate': np.random.beta(2, 8),  # Rarely passes after failure
            'duration_mean': np.random.uniform(0.1, 5),
            'duration_std': np.random.uniform(0.01, 0.5),
            'has_sleep': np.random.choice([True, False], p=[0.1, 0.9]),
            'has_time_dependency': np.random.choice([True, False], p=[0.1, 0.9]),
            'has_random': np.random.choice([True, False], p=[0.15, 0.85]),
            'has_network_call': np.random.choice([True, False], p=[0.1, 0.9]),
            'has_async': np.random.choice([True, False], p=[0.2, 0.8]),
            'has_concurrency': np.random.choice([True, False], p=[0.1, 0.9]),
            'has_shared_state': np.random.choice([True, False], p=[0.05, 0.95]),
            'cyclomatic_complexity': int(np.random.gamma(2, 1.5)),
        }
        
        test['duration_cv'] = test['duration_std'] / max(test['duration_mean'], 0.1)
        test['first_run_failure_rate'] = np.random.uniform(0, 0.2)
        test['consecutive_failures'] = int(np.random.exponential(0.5))
        test['total_executions'] = int(np.random.uniform(10, 100))
        test['test_length'] = int(np.random.gamma(4, 40))
        
        data.append(test)
    
    # Shuffle
    random.shuffle(data)
    
    # Save as CSV
    output_file = DATA_DIR / "synthetic_training_data.csv"
    
    with open(output_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    
    print(f"Synthetic dataset with {n_samples} samples saved to {output_file}")
    return output_file


def download_deflaker_data():
    """
    Download DeFlaker dataset.
    
    Paper: "DeFlaker: Automatically Detecting Flaky Tests"
    """
    print("Downloading DeFlaker dataset info...")
    
    output_file = DATA_DIR / "deflaker_info.json"
    
    with open(output_file, 'w') as f:
        json.dump({
            "source": "DeFlaker",
            "paper": "DeFlaker: Automatically Detecting Flaky Tests",
            "github": "https://github.com/gmu-swe/deflaker",
            "note": "Uses test coverage and execution order analysis"
        }, f, indent=2)
    
    print(f"DeFlaker dataset info saved to {output_file}")
    return output_file


def main():
    """Download all datasets."""
    print("=" * 60)
    print("Downloading Flaky Test Datasets")
    print("=" * 60)
    print()
    
    datasets_info = []
    
    # Download dataset information
    datasets_info.append(download_idflakies_data())
    print()
    
    datasets_info.append(download_flakeflagger_data())
    print()
    
    datasets_info.append(download_idoft_data())
    print()
    
    datasets_info.append(download_deflaker_data())
    print()
    
    # Create synthetic data for immediate use
    synthetic_file = create_synthetic_training_data()
    print()
    
    print("=" * 60)
    print("Dataset Download Summary")
    print("=" * 60)
    print()
    print("Real datasets require manual download or repository cloning:")
    for info_file in datasets_info:
        print(f"  - {info_file.name}")
    print()
    print(f"Synthetic dataset ready for immediate use:")
    print(f"  - {synthetic_file}")
    print()
    print("Next steps:")
    print("  1. Review dataset info files in data/raw/")
    print("  2. Clone relevant repositories for real datasets")
    print("  3. Run training pipeline with synthetic data first")
    print("  4. Replace with real data when available")
    print()
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
