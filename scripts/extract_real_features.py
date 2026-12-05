"""
Extract real features from IDoFT test source code.

This script:
1. Selects a focused set of well-known projects from IDoFT
2. Clones repos at specific commits
3. Extracts actual test source code
4. Parses AST for real static features
5. Creates dataset with NO label leakage
"""
import pandas as pd
import subprocess
import tempfile
import shutil
from pathlib import Path
import re
import ast as python_ast
from typing import Dict, List, Optional
import javalang
import json

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"
OUTPUT_DIR = Path(__file__).parent.parent / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Select well-known projects with many tests
FOCUS_PROJECTS = [
    "https://github.com/mockito/mockito",
    "https://github.com/reactor/reactor-core", 
    "https://github.com/alibaba/fastjson",
    "https://github.com/apache/incubator-dubbo",
    "https://github.com/google/guava",
    "https://github.com/alibaba/druid",
]


def extract_java_static_features(source_code: str) -> Dict[str, bool]:
    """Extract static features from Java test source using regex patterns."""
    features = {
        'has_sleep': False,
        'has_time_dependency': False,
        'has_random': False,
        'has_network_call': False,
        'has_async': False,
        'has_concurrency': False,
        'has_shared_state': False,
    }
    
    # Sleep patterns
    if re.search(r'\bThread\.sleep\(|TimeUnit\.\w+\.sleep\(', source_code):
        features['has_sleep'] = True
    
    # Time dependency patterns
    if re.search(r'\bSystem\.currentTimeMillis\(|System\.nanoTime\(|LocalDateTime\.now\(|Instant\.now\(|Clock\.', source_code):
        features['has_time_dependency'] = True
    
    # Random patterns
    if re.search(r'\bnew Random\(|Math\.random\(|UUID\.randomUUID\(|ThreadLocalRandom\.', source_code):
        features['has_random'] = True
    
    # Network patterns
    if re.search(r'\bHttpClient|RestTemplate|URL\(|URLConnection|Socket\(|ServerSocket\(', source_code):
        features['has_network_call'] = True
    
    # Async patterns  
    if re.search(r'\bCompletableFuture|@Async|ExecutorService|Future<|async\(', source_code):
        features['has_async'] = True
    
    # Concurrency patterns
    if re.search(r'\bsynchronized\(|ReentrantLock|Semaphore|CountDownLatch|CyclicBarrier|AtomicInteger|AtomicReference', source_code):
        features['has_concurrency'] = True
    
    # Shared state patterns (static fields)
    if re.search(r'\bstatic\s+\w+\s+\w+\s*=|@BeforeClass|@AfterClass', source_code):
        features['has_shared_state'] = True
    
    return features


def clone_repo_at_commit(repo_url: str, commit_sha: str, target_dir: Path) -> bool:
    """Clone a specific commit of a repository."""
    try:
        # Clone with depth 1 for speed
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(target_dir)],
            check=True,
            capture_output=True,
            timeout=120
        )
        
        # Fetch the specific commit
        subprocess.run(
            ["git", "-C", str(target_dir), "fetch", "--depth", "1", "origin", commit_sha],
            check=True,
            capture_output=True,
            timeout=60
        )
        
        # Checkout the commit
        subprocess.run(
            ["git", "-C", str(target_dir), "checkout", commit_sha],
            check=True,
            capture_output=True,
            timeout=30
        )
        
        return True
    except Exception as e:
        print(f"  Error cloning {repo_url} at {commit_sha}: {e}")
        return False


def find_test_file(repo_dir: Path, test_name: str, module_path: str) -> Optional[Path]:
    """Find the test file in the repository."""
    # Parse test name: packageName.ClassName.methodName
    parts = test_name.rsplit('.', 1)
    if len(parts) != 2:
        return None
    
    class_path = parts[0].replace('.', '/') + '.java'
    
    # Try common test directories
    search_dirs = [
        repo_dir / module_path / "src" / "test" / "java",
        repo_dir / "src" / "test" / "java",
        repo_dir / module_path / "test",
        repo_dir / "test",
    ]
    
    for search_dir in search_dirs:
        test_file = search_dir / class_path
        if test_file.exists():
            return test_file
    
    return None


def process_project_tests(project_url: str, df: pd.DataFrame) -> List[Dict]:
    """Process all tests from a project."""
    project_tests = []
    project_df = df[df['Project URL'] == project_url]
    
    print(f"\nProcessing {project_url}")
    print(f"  Found {len(project_df)} flaky tests")
    
    # Group by commit to minimize clones
    for commit_sha in project_df['SHA Detected'].unique()[:3]:  # Limit to 3 commits per project
        commit_df = project_df[project_df['SHA Detected'] == commit_sha]
        print(f"  Commit {commit_sha[:8]}: {len(commit_df)} tests")
        
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_dir = Path(tmpdir) / "repo"
            
            if not clone_repo_at_commit(project_url, commit_sha, repo_dir):
                continue
            
            for idx, row in commit_df.head(10).iterrows():  # Process up to 10 tests per commit
                test_name = row['Fully-Qualified Test Name (packageName.ClassName.methodName)']
                module_path = row['Module Path'] if row['Module Path'] != '.' else ''
                
                # Find test file
                test_file = find_test_file(repo_dir, test_name, module_path)
                
                if test_file and test_file.exists():
                    try:
                        source_code = test_file.read_text(encoding='utf-8', errors='ignore')
                        
                        # Extract static features from actual source
                        static_features = extract_java_static_features(source_code)
                        
                        project_tests.append({
                            'test_name': test_name,
                            'project_url': project_url,
                            'commit_sha': commit_sha,
                            'is_flaky': True,
                            'source_length': len(source_code),
                            **static_features
                        })
                        
                    except Exception as e:
                        print(f"    Error reading {test_file}: {e}")
                else:
                    print(f"    Could not find: {test_name}")
            
            # Also extract some stable tests from same project
            # Look for other test files that aren't in the flaky list
            test_dirs = [repo_dir / "src" / "test" / "java"]
            stable_count = 0
            
            for test_dir in test_dirs:
                if not test_dir.exists():
                    continue
                
                for test_file in test_dir.rglob("*Test.java"):
                    if stable_count >= 20:  # Limit stable tests per commit
                        break
                    
                    try:
                        source_code = test_file.read_text(encoding='utf-8', errors='ignore')
                        
                        # Quick check if this test is in flaky list
                        test_simple_name = test_file.stem
                        is_in_flaky = any(test_simple_name in t for t in commit_df['Fully-Qualified Test Name (packageName.ClassName.methodName)'].values)
                        
                        if not is_in_flaky:
                            static_features = extract_java_static_features(source_code)
                            
                            project_tests.append({
                                'test_name': f"{test_file.stem}.unknown",
                                'project_url': project_url,
                                'commit_sha': commit_sha,
                                'is_flaky': False,
                                'source_length': len(source_code),
                                **static_features
                            })
                            stable_count += 1
                    
                    except Exception as e:
                        pass
            
            print(f"    Extracted {stable_count} stable tests")
    
    return project_tests


def main():
    """Main extraction pipeline."""
    print("=" * 70)
    print("Real Feature Extraction from IDoFT")
    print("=" * 70)
    print()
    
    # Load IDoFT data
    pr_data = pd.read_csv(DATA_DIR / "idoft_pr_data.csv")
    print(f"Loaded {len(pr_data)} flaky tests from IDoFT")
    print()
    
    # Process focused projects
    all_tests = []
    
    for project_url in FOCUS_PROJECTS:
        project_tests = process_project_tests(project_url, pr_data)
        all_tests.extend(project_tests)
        print(f"  Total extracted so far: {len(all_tests)} tests")
        
        # Stop if we have enough
        if len(all_tests) >= 500:
            break
    
    # Save dataset
    if all_tests:
        df = pd.DataFrame(all_tests)
        output_file = OUTPUT_DIR / "real_idoft_features.csv"
        df.to_csv(output_file, index=False)
        
        print()
        print("=" * 70)
        print("Extraction Complete")
        print("=" * 70)
        print(f"Total tests: {len(df)}")
        print(f"Flaky: {df['is_flaky'].sum()}")
        print(f"Stable: {(~df['is_flaky']).sum()}")
        print(f"Saved to: {output_file}")
        print()
        print("Static feature distribution:")
        for col in ['has_sleep', 'has_time_dependency', 'has_random', 'has_network_call', 'has_async', 'has_concurrency', 'has_shared_state']:
            print(f"  {col}: {df[col].sum()} ({df[col].sum()/len(df)*100:.1f}%)")
    else:
        print("No tests extracted!")
        return 1
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
