#!/usr/bin/env python3
"""
Jitter CLI - Flaky Test Scanner

Scans any repository for flaky test risks using:
1. Static analysis (6 patterns: sleep, time, random, network, concurrency, shared state)
2. ML predictions (if extractable features available: execution time, git churn)
3. Clear labeling when in static-only mode

Usage:
    jitter scan <repo_path> [--output=json|table]
    jitter scan <github_url> [--output=json|table]
"""
import sys
import argparse
import json
from pathlib import Path
import tempfile
import subprocess
import re
from typing import List, Dict, Optional
import numpy as np

# Feature extraction patterns (static analysis)
STATIC_PATTERNS = {
    'has_sleep': [
        r'\bThread\.sleep\(',
        r'\bTimeUnit\.\w+\.sleep\(',
        r'\btime\.sleep\(',
        r'\bawait\s+asyncio\.sleep\(',
        r'\bawait\s+Task\.Delay\(',
    ],
    'has_time_dependency': [
        r'\bSystem\.currentTimeMillis\(',
        r'\bSystem\.nanoTime\(',
        r'\bLocalDateTime\.now\(',
        r'\bInstant\.now\(',
        r'\bZonedDateTime\.now\(',
        r'\bdatetime\.now\(',
        r'\btime\.time\(',
        r'\bDateTime\.Now',
        r'\bDateTime\.UtcNow',
    ],
    'has_random': [
        r'\bnew Random\(',
        r'\bMath\.random\(',
        r'\bUUID\.randomUUID\(',
        r'\bThreadLocalRandom\.',
        r'\brandom\.\w+\(',
        r'\bRandom\(\)',
        r'\bGuid\.NewGuid\(',
    ],
    'has_network_call': [
        r'\bHttpClient',
        r'\bRestTemplate',
        r'\bURL\(',
        r'\bURLConnection',
        r'\bSocket\(',
        r'\bServerSocket\(',
        r'\brequests\.',
        r'\bhttp\.',
        r'\burllib',
        r'\bHttpWebRequest',
    ],
    'has_async': [
        r'\bCompletableFuture',
        r'\b@Async',
        r'\bExecutorService',
        r'\bFuture<',
        r'\basync\s+def\s+',
        r'\bawait\s+',
        r'\basync\s+Task',
        r'\basync\s+with\s+',
    ],
    'has_concurrency': [
        r'\bsynchronized\(',
        r'\bReentrantLock',
        r'\bSemaphore',
        r'\bCountDownLatch',
        r'\bCyclicBarrier',
        r'\bAtomic\w+',
        r'\bthreading\.',
        r'\bThread\(',
        r'\bTask\.Run\(',
        r'\block\s+\(',
        r'\bqueue\.Queue',
    ],
    'has_shared_state': [
        r'\bstatic\s+\w+\s+\w+\s*=',
        r'\b@BeforeClass',
        r'\b@AfterClass',
        r'\b@BeforeAll',
        r'\b@AfterAll',
        r'\bglobal\s+\w+',
        r'\bstatic\s+class\s+\w+',
    ],
}

# Map to FlakeFlagger test smell features
TEST_SMELL_MAP = {
    'assertion-roulette': r'\bassert\w*\([^)]*,\s*\bassert',
    'conditional-test-logic': r'\bif\s*\(|\belse\s+|\bswitch\s*\(',
    'eager-test': r'@Test.*@Test',
    'fire-and-forget': r'(Thread|Executor|async).*(?!join|await|get)',
    'indirect-testing': r'(private|protected)\s+\w+\s+\w+\s*\(',
    'mystery-guest': r'(File|Path|Resource|InputStream)',
    'resource-optimism': r'(File|Socket|Connection|Stream).*(?!close|finally)',
    'test-run-war': r'(System\.(out|err)|printStackTrace)',
}


def find_test_files(repo_path: Path, language: str = 'auto') -> List[Path]:
    """Find test files in repository."""
    test_files = []
    
    if language == 'auto':
        # Detect language
        has_java = (list(repo_path.glob("pom.xml")) or 
                    list(repo_path.glob("build.gradle")) or 
                    list(repo_path.glob("build.gradle.kts")))
        has_python = (list(repo_path.glob("setup.py")) or 
                      list(repo_path.glob("pyproject.toml")) or 
                      list(repo_path.glob("requirements.txt")) or
                      list(repo_path.glob("pytest.ini")))
        has_csharp = list(repo_path.glob("*.csproj"))
        
        if has_java:
            language = 'java'
        elif has_python:
            language = 'python'
        elif has_csharp:
            language = 'csharp'
    
    # Find test files
    if language == 'java':
        for test_file in repo_path.rglob("*.java"):
            if '/test/' in str(test_file) or test_file.name.endswith('Test.java') or test_file.name.endswith('Tests.java'):
                test_files.append(test_file)
    elif language == 'python':
        for test_file in repo_path.rglob("*.py"):
            if test_file.name.startswith('test_') or test_file.name.endswith('_test.py') or '/tests/' in str(test_file):
                test_files.append(test_file)
    elif language == 'csharp':
        for test_file in repo_path.rglob("*.cs"):
            if test_file.name.endswith('Test.cs') or test_file.name.endswith('Tests.cs'):
                test_files.append(test_file)
    
    return list(set(test_files))


def extract_static_features(source_code: str) -> Dict[str, float]:
    """Extract static features matching the extractable model."""
    features = {}
    
    # Test smells (8 features)
    for smell, pattern in TEST_SMELL_MAP.items():
        features[smell] = float(bool(re.search(pattern, source_code, re.MULTILINE | re.DOTALL)))
    
    # Code metrics
    features['testLength'] = float(len(source_code))
    features['numAsserts'] = float(len(re.findall(r'\bassert\w*\(', source_code, re.IGNORECASE)))
    
    # ExecutionTime (default 0, will be filled if JUnit data available)
    features['ExecutionTime'] = 0.0
    
    # Git churn (defaults, will be filled if git data available)
    features['hIndexModificationsPerCoveredLine_window10'] = 0.0
    features['hIndexModificationsPerCoveredLine_window50'] = 0.0
    
    return features


def extract_git_churn(repo_path: Path, file_path: Path) -> Dict[str, float]:
    """Extract git churn features."""
    features = {
        'hIndexModificationsPerCoveredLine_window10': 0.0,
        'hIndexModificationsPerCoveredLine_window50': 0.0,
    }
    
    try:
        # Get commit count in last 10 and 50 commits
        result = subprocess.run(
            ['git', '-C', str(repo_path), 'log', '--oneline', '-50', str(file_path)],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            commits = result.stdout.strip().split('\n')
            commit_count = len([c for c in commits if c])
            
            # Approximate h-index: min(commits, threshold)
            features['hIndexModificationsPerCoveredLine_window10'] = float(min(commit_count, 10))
            features['hIndexModificationsPerCoveredLine_window50'] = float(min(commit_count, 50))
    except:
        pass
    
    return features


def detect_root_causes(source_code: str) -> List[str]:
    """Detect flakiness root causes from static patterns."""
    root_causes = []
    
    for feature_name, patterns in STATIC_PATTERNS.items():
        if any(re.search(p, source_code) for p in patterns):
            # Map to human-readable cause
            if feature_name == 'has_sleep':
                root_causes.append("TIMING")
            elif feature_name == 'has_time_dependency':
                root_causes.append("TIME_DEPENDENT")
            elif feature_name == 'has_random':
                root_causes.append("RANDOMNESS")
            elif feature_name == 'has_network_call':
                root_causes.append("NETWORK")
            elif feature_name == 'has_async' or feature_name == 'has_concurrency':
                if "CONCURRENCY" not in root_causes:
                    root_causes.append("CONCURRENCY")
            elif feature_name == 'has_shared_state':
                root_causes.append("SHARED_STATE")
    
    return root_causes if root_causes else ["NONE_DETECTED"]


def scan_repository(repo_path: Path, model_path: Optional[Path] = None) -> List[Dict]:
    """Scan repository for flaky test risks."""
    
    # Find test files
    test_files = find_test_files(repo_path)
    
    if not test_files:
        print(f"No test files found in {repo_path}", file=sys.stderr)
        return []
    
    print(f"Found {len(test_files)} test files")
    
    # Load model if available
    model = None
    scaler = None
    feature_names = []
    
    if model_path and model_path.exists():
        try:
            import joblib
            model = joblib.load(model_path)
            scaler_path = model_path.parent / "feature_scaler_extractable.pkl"
            features_path = model_path.parent / "extractable_features.json"
            
            if scaler_path.exists():
                scaler = joblib.load(scaler_path)
            
            if features_path.exists():
                with open(features_path) as f:
                    feature_names = json.load(f)
            
            print(f"Loaded extractable model from {model_path}")
            print(f"Model uses {len(feature_names)} features")
        except Exception as e:
            print(f"Warning: Could not load model: {e}", file=sys.stderr)
            model = None
    else:
        print("No model found - running in static-only mode")
    
    # Scan each test file
    results = []
    
    for test_file in test_files:
        try:
            source_code = test_file.read_text(encoding='utf-8', errors='ignore')
            
            # Extract static features
            static_features = extract_static_features(source_code)
            
            # Add git churn if in git repo
            try:
                git_features = extract_git_churn(repo_path, test_file)
                static_features.update(git_features)
            except:
                pass
            
            # ML prediction if model available
            risk_score = 0.0
            prediction = "STATIC_ONLY"
            
            if model and scaler and feature_names:
                try:
                    # Build feature vector in correct order
                    feature_vector = [static_features.get(feat, 0.0) for feat in feature_names]
                    X = np.array([feature_vector])
                    X_scaled = scaler.transform(X)
                    risk_score = float(model.predict_proba(X_scaled)[0, 1])
                    
                    # Use threshold
                    prediction = "LIKELY_FLAKY" if risk_score > 0.5 else "LIKELY_STABLE"
                except Exception as e:
                    print(f"Warning: Prediction failed for {test_file.name}: {e}", file=sys.stderr)
                    risk_score = 0.0
                    prediction = "STATIC_ONLY"
            
            # Detect root causes from patterns
            root_causes = detect_root_causes(source_code)
            
            results.append({
                'test_file': str(test_file.relative_to(repo_path)),
                'test_name': test_file.stem,
                'risk_score': risk_score,
                'prediction': prediction,
                'root_causes': root_causes,
                'num_patterns': len([c for c in root_causes if c != "NONE_DETECTED"]),
                'static_features': {
                    'test_length': len(source_code),
                    'num_asserts': int(static_features.get('numAsserts', 0)),
                    'git_churn_window10': static_features.get('hIndexModificationsPerCoveredLine_window10', 0),
                }
            })
            
        except Exception as e:
            print(f"Error processing {test_file}: {e}", file=sys.stderr)
    
    # Sort by risk score, then by number of patterns
    results.sort(key=lambda x: (x['risk_score'], x['num_patterns']), reverse=True)
    
    return results


def print_table(results: List[Dict]):
    """Print results as formatted table."""
    if not results:
        print("No tests found")
        return
    
    # Header
    print()
    print("=" * 100)
    print(f"Jitter Scan Results: {len(results)} tests analyzed")
    print("=" * 100)
    print()
    
    # Summary
    if results[0]['prediction'] != "STATIC_ONLY":
        likely_flaky = sum(1 for r in results if r['prediction'] == "LIKELY_FLAKY")
        print(f"ML Prediction: {likely_flaky}/{len(results)} predicted flaky ({likely_flaky/len(results)*100:.1f}%)")
    else:
        print("Mode: STATIC_ONLY (no ML predictions)")
    
    with_causes = sum(1 for r in results if "NONE_DETECTED" not in r['root_causes'])
    print(f"Static patterns: {with_causes}/{len(results)} tests with risk factors ({with_causes/len(results)*100:.1f}%)")
    
    # Risk score distribution
    if results[0]['prediction'] != "STATIC_ONLY":
        avg_risk = sum(r['risk_score'] for r in results) / len(results)
        max_risk = max(r['risk_score'] for r in results)
        print(f"Risk scores: avg={avg_risk:.3f}, max={max_risk:.3f}")
    
    print()
    
    # Top risks
    print("Top 20 Highest Risk Tests:")
    print("-" * 100)
    print(f"{'Test File':<50} {'Risk':<8} {'Patterns':<6} {'Causes':<30}")
    print("-" * 100)
    
    for result in results[:20]:
        test_file = result['test_file']
        if len(test_file) > 48:
            test_file = "..." + test_file[-45:]
        
        risk = f"{result['risk_score']:.3f}" if result['risk_score'] > 0 else "N/A"
        num_pat = str(result['num_patterns'])
        
        causes = ", ".join(result['root_causes'][:2])
        if len(causes) > 28:
            causes = causes[:25] + "..."
        
        print(f"{test_file:<50} {risk:<8} {num_pat:<6} {causes:<30}")
    
    print("-" * 100)
    print()


def print_json(results: List[Dict]):
    """Print results as JSON."""
    # Clean up for JSON serialization
    for result in results:
        result['risk_score'] = float(result['risk_score'])
    
    print(json.dumps(results, indent=2))


def clone_github_repo(github_url: str) -> Path:
    """Clone GitHub repository to temp directory."""
    temp_dir = Path(tempfile.mkdtemp(prefix="jitter_scan_"))
    
    print(f"Cloning {github_url}...")
    subprocess.run(
        ["git", "clone", "--depth", "1", github_url, str(temp_dir)],
        check=True,
        capture_output=True
    )
    
    return temp_dir


def main():
    parser = argparse.ArgumentParser(description="Jitter - Flaky Test Scanner")
    parser.add_argument("command", choices=["scan"], help="Command to run")
    parser.add_argument("target", help="Repository path or GitHub URL")
    parser.add_argument("--output", choices=["json", "table"], default="table", help="Output format")
    parser.add_argument("--model", help="Path to trained model (optional)")
    
    args = parser.parse_args()
    
    # Determine target path
    cleanup = False
    if args.target.startswith("https://github.com/") or args.target.startswith("git@github.com"):
        try:
            repo_path = clone_github_repo(args.target)
            cleanup = True
        except Exception as e:
            print(f"Error cloning repository: {e}", file=sys.stderr)
            return 1
    else:
        repo_path = Path(args.target).resolve()
    
    if not repo_path.exists():
        print(f"Error: Repository not found: {repo_path}", file=sys.stderr)
        return 1
    
    print(f"Scanning repository: {repo_path}")
    
    # Find model
    model_path = None
    if args.model:
        model_path = Path(args.model)
    else:
        # Try default location
        default_model = Path(__file__).parent / "data" / "models" / "flaky_detector_extractable.pkl"
        if default_model.exists():
            model_path = default_model
    
    # Scan
    try:
        results = scan_repository(repo_path, model_path)
        
        if args.output == "json":
            print_json(results)
        else:
            print_table(results)
        
        # Save to file
        output_file = Path("jitter_scan_results.json")
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_file}")
        
    finally:
        if cleanup:
            import shutil
            shutil.rmtree(repo_path, ignore_errors=True)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
