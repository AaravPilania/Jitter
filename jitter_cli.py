#!/usr/bin/env python3
"""
Jitter CLI - Flaky Test Scanner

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
import joblib
import numpy as np
import pandas as pd

# Feature extraction patterns (static analysis)
STATIC_PATTERNS = {
    'has_sleep': [
        r'\bThread\.sleep\(',
        r'\bTimeUnit\.\w+\.sleep\(',
        r'\btime\.sleep\(',
        r'\bThread\.Sleep\(',
        r'\bawait\s+Task\.Delay\(',
    ],
    'has_time_dependency': [
        r'\bSystem\.currentTimeMillis\(',
        r'\bSystem\.nanoTime\(',
        r'\bLocalDateTime\.now\(',
        r'\bInstant\.now\(',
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
        r'\brandom\.',
        r'\bRandom\(',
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
        r'\bHttpWebRequest',
    ],
    'has_async': [
        r'\bCompletableFuture',
        r'\b@Async',
        r'\bExecutorService',
        r'\bFuture<',
        r'\basync\s+def',
        r'\bawait\s+',
        r'\basync\s+Task',
    ],
    'has_concurrency': [
        r'\bsynchronized\(',
        r'\bReentrantLock',
        r'\bSemaphore',
        r'\bCountDownLatch',
        r'\bCyclicBarrier',
        r'\bAtomicInteger',
        r'\bthreading\.',
        r'\bThread\(',
        r'\bTask\.Run\(',
        r'\block\s+\(',
    ],
    'has_shared_state': [
        r'\bstatic\s+\w+\s+\w+\s*=',
        r'\b@BeforeClass',
        r'\b@AfterClass',
        r'\bglobal\s+\w+',
        r'\bstatic\s+class',
    ],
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
        # Java test patterns
        for test_file in repo_path.rglob("*.java"):
            if '/test/' in str(test_file) or test_file.name.endswith('Test.java') or test_file.name.endswith('Tests.java'):
                test_files.append(test_file)
    elif language == 'python':
        # Python test patterns
        for test_file in repo_path.rglob("*.py"):
            if test_file.name.startswith('test_') or test_file.name.endswith('_test.py') or '/tests/' in str(test_file):
                test_files.append(test_file)
    elif language == 'csharp':
        for test_file in repo_path.rglob("*.cs"):
            if test_file.name.endswith('Test.cs') or test_file.name.endswith('Tests.cs'):
                test_files.append(test_file)
    
    return list(set(test_files))


def extract_static_features(source_code: str) -> Dict[str, int]:
    """Extract static features from test source code."""
    features = {}
    
    for feature_name, patterns in STATIC_PATTERNS.items():
        features[feature_name] = int(any(re.search(p, source_code) for p in patterns))
    
    # Additional metrics
    features['test_length'] = len(source_code)
    features['num_asserts'] = len(re.findall(r'\bassert\w*\(', source_code, re.IGNORECASE))
    
    return features


def parse_junit_xml(xml_path: Path) -> Dict[str, Dict]:
    """Parse JUnit XML for execution metrics."""
    import xml.etree.ElementTree as ET
    
    results = {}
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        for testcase in root.findall('.//testcase'):
            name = testcase.get('name', '')
            classname = testcase.get('classname', '')
            time = float(testcase.get('time', 0))
            
            full_name = f"{classname}.{name}" if classname else name
            
            # Check if failed
            failure = testcase.find('failure')
            error = testcase.find('error')
            skipped = testcase.find('skipped')
            
            results[full_name] = {
                'execution_time': time,
                'failed': failure is not None or error is not None,
                'skipped': skipped is not None
            }
    except Exception as e:
        print(f"Warning: Could not parse JUnit XML: {e}", file=sys.stderr)
    
    return results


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
    if model_path and model_path.exists():
        try:
            model = joblib.load(model_path)
            scaler_path = model_path.parent / "feature_scaler_paper_match.pkl"
            if scaler_path.exists():
                scaler = joblib.load(scaler_path)
            print(f"Loaded model from {model_path}")
        except Exception as e:
            print(f"Warning: Could not load model: {e}", file=sys.stderr)
    
    # Look for JUnit XML results
    junit_results = {}
    for xml_file in repo_path.rglob("TEST-*.xml"):
        junit_results.update(parse_junit_xml(xml_file))
    
    for xml_file in repo_path.rglob("**/surefire-reports/*.xml"):
        junit_results.update(parse_junit_xml(xml_file))
    
    for xml_file in repo_path.rglob("**/test-results/**/*.xml"):
        junit_results.update(parse_junit_xml(xml_file))
    
    if junit_results:
        print(f"Found execution data for {len(junit_results)} tests")
    
    # Scan each test file
    results = []
    
    for test_file in test_files:
        try:
            source_code = test_file.read_text(encoding='utf-8', errors='ignore')
            
            # Extract static features
            static_features = extract_static_features(source_code)
            
            # Build feature vector for model
            risk_score = 0.0
            prediction = "UNKNOWN"
            
            if model and scaler:
                # Create feature vector matching model training
                feature_vector = [
                    0,  # assertion-roulette
                    0,  # conditional-test-logic
                    0,  # eager-test
                    0,  # fire-and-forget
                    0,  # indirect-testing
                    0,  # mystery-guest
                    0,  # resource-optimism
                    0,  # test-run-war
                    min(static_features['test_length'], 10000) / 100,  # testLength
                    static_features['num_asserts'],  # numAsserts
                    0,  # numCoveredLines
                    0,  # ExecutionTime
                    0,  # projectSourceLinesCovered
                    0,  # projectSourceClassesCovered
                    0,  # hIndexModificationsPerCoveredLine_window5
                    0,  # hIndexModificationsPerCoveredLine_window10
                    0,  # hIndexModificationsPerCoveredLine_window25
                    0,  # hIndexModificationsPerCoveredLine_window50
                    0,  # num_third_party_libs
                ]
                
                # Get execution time if available
                test_name = test_file.stem
                for junit_name, junit_data in junit_results.items():
                    if test_name in junit_name:
                        feature_vector[11] = junit_data['execution_time']
                        break
                
                # Predict
                try:
                    X = np.array([feature_vector])
                    X_scaled = scaler.transform(X)
                    risk_score = float(model.predict_proba(X_scaled)[0, 1])
                    prediction = "LIKELY_FLAKY" if risk_score > 0.5 else "LIKELY_STABLE"
                except Exception as e:
                    print(f"Warning: Prediction failed for {test_file}: {e}", file=sys.stderr)
            
            # Determine root causes from static features
            root_causes = []
            if static_features['has_sleep']:
                root_causes.append("TIMING")
            if static_features['has_time_dependency']:
                root_causes.append("TIME_DEPENDENT")
            if static_features['has_random']:
                root_causes.append("RANDOMNESS")
            if static_features['has_network_call']:
                root_causes.append("NETWORK")
            if static_features['has_async'] or static_features['has_concurrency']:
                root_causes.append("CONCURRENCY")
            if static_features['has_shared_state']:
                root_causes.append("SHARED_STATE")
            
            if not root_causes:
                root_causes = ["NONE_DETECTED"]
            
            # Get execution info
            execution_time = None
            for junit_name, junit_data in junit_results.items():
                if test_file.stem in junit_name:
                    execution_time = junit_data['execution_time']
                    break
            
            results.append({
                'test_file': str(test_file.relative_to(repo_path)),
                'test_name': test_file.stem,
                'risk_score': risk_score,
                'prediction': prediction if model else "STATIC_ONLY",
                'root_causes': root_causes,
                'execution_time': execution_time,
                'static_features': static_features
            })
            
        except Exception as e:
            print(f"Error processing {test_file}: {e}", file=sys.stderr)
    
    # Sort by risk score
    results.sort(key=lambda x: x['risk_score'], reverse=True)
    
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
        print(f"Predicted Flaky: {likely_flaky}/{len(results)} ({likely_flaky/len(results)*100:.1f}%)")
    else:
        print("Static analysis only (no ML model predictions)")
    
    with_causes = sum(1 for r in results if "NONE_DETECTED" not in r['root_causes'])
    print(f"With risk factors: {with_causes}/{len(results)} ({with_causes/len(results)*100:.1f}%)")
    print()
    
    # Top risks
    print("Top 20 Highest Risk Tests:")
    print("-" * 100)
    print(f"{'Test File':<50} {'Risk':<8} {'Causes':<30} {'Time':<8}")
    print("-" * 100)
    
    for result in results[:20]:
        test_file = result['test_file']
        if len(test_file) > 48:
            test_file = "..." + test_file[-45:]
        
        risk = f"{result['risk_score']:.3f}" if result['risk_score'] > 0 else "N/A"
        causes = ", ".join(result['root_causes'][:2])
        if len(causes) > 28:
            causes = causes[:25] + "..."
        
        time_str = f"{result['execution_time']:.2f}s" if result['execution_time'] else "N/A"
        
        print(f"{test_file:<50} {risk:<8} {causes:<30} {time_str:<8}")
    
    print("-" * 100)
    print()


def print_json(results: List[Dict]):
    """Print results as JSON."""
    # Clean up for JSON serialization
    for result in results:
        result['risk_score'] = float(result['risk_score'])
        if result['execution_time']:
            result['execution_time'] = float(result['execution_time'])
    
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
        default_model = Path(__file__).parent / "data" / "models" / "flaky_detector_rf_paper_match.pkl"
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
