"""
Real feature extraction that works on ANY repository.

Features that can be extracted without FlakeFlagger's pre-computed data:
1. Static AST patterns (sleep, time, random, network, concurrency, shared state)
2. Test file metrics (length, complexity)
3. Execution history from JUnit XML or GitHub Actions (if available)
4. Git history (churn, recency)
"""
import re
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET
from datetime import datetime


class RealFeatureExtractor:
    """Extract features that can be computed on any repository."""
    
    # Static patterns
    SLEEP_PATTERNS = [
        r'\bThread\.sleep\(',
        r'\bTimeUnit\.\w+\.sleep\(',
        r'\btime\.sleep\(',
        r'\bawait\s+asyncio\.sleep\(',
        r'\bawait\s+Task\.Delay\(',
    ]
    
    TIME_PATTERNS = [
        r'\bSystem\.currentTimeMillis\(',
        r'\bSystem\.nanoTime\(',
        r'\bLocalDateTime\.now\(',
        r'\bInstant\.now\(',
        r'\bZonedDateTime\.now\(',
        r'\bdatetime\.now\(',
        r'\btime\.time\(',
        r'\bDateTime\.Now',
        r'\bDateTime\.UtcNow',
    ]
    
    RANDOM_PATTERNS = [
        r'\bnew Random\(',
        r'\bMath\.random\(',
        r'\bUUID\.randomUUID\(',
        r'\bThreadLocalRandom\.',
        r'\brandom\.\w+\(',
        r'\bRandom\(\)',
        r'\bGuid\.NewGuid\(',
    ]
    
    NETWORK_PATTERNS = [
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
    ]
    
    ASYNC_PATTERNS = [
        r'\bCompletableFuture',
        r'\b@Async',
        r'\bExecutorService',
        r'\bFuture<',
        r'\basync\s+def\s+',
        r'\bawait\s+',
        r'\basync\s+Task',
        r'\basync\s+with\s+',
    ]
    
    CONCURRENCY_PATTERNS = [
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
    ]
    
    SHARED_STATE_PATTERNS = [
        r'\bstatic\s+\w+\s+\w+\s*=',
        r'\b@BeforeClass',
        r'\b@AfterClass',
        r'\b@BeforeAll',
        r'\b@AfterAll',
        r'\bglobal\s+\w+',
        r'\bstatic\s+class\s+\w+',
    ]
    
    def extract_static_features(self, source_code: str) -> Dict[str, float]:
        """Extract static features from test source code."""
        features = {}
        
        # Pattern detection
        features['has_sleep'] = float(any(re.search(p, source_code) for p in self.SLEEP_PATTERNS))
        features['has_time_dependency'] = float(any(re.search(p, source_code) for p in self.TIME_PATTERNS))
        features['has_random'] = float(any(re.search(p, source_code) for p in self.RANDOM_PATTERNS))
        features['has_network_call'] = float(any(re.search(p, source_code) for p in self.NETWORK_PATTERNS))
        features['has_async'] = float(any(re.search(p, source_code) for p in self.ASYNC_PATTERNS))
        features['has_concurrency'] = float(any(re.search(p, source_code) for p in self.CONCURRENCY_PATTERNS))
        features['has_shared_state'] = float(any(re.search(p, source_code) for p in self.SHARED_STATE_PATTERNS))
        
        # Code metrics
        features['test_length'] = len(source_code)
        features['num_asserts'] = len(re.findall(r'\bassert\w*\(', source_code, re.IGNORECASE))
        features['num_lines'] = source_code.count('\n') + 1
        
        return features
    
    def extract_execution_features(self, test_name: str, junit_data: Dict[str, Dict]) -> Dict[str, float]:
        """Extract execution features from JUnit XML history."""
        features = {
            'execution_time_mean': 0.0,
            'execution_time_std': 0.0,
            'pass_fail_flip_rate': 0.0,
            'failure_rate': 0.0,
        }
        
        if test_name not in junit_data:
            return features
        
        history = junit_data[test_name]
        
        if 'times' in history and history['times']:
            times = history['times']
            features['execution_time_mean'] = sum(times) / len(times) if times else 0.0
            if len(times) > 1:
                mean = features['execution_time_mean']
                variance = sum((t - mean) ** 2 for t in times) / len(times)
                features['execution_time_std'] = variance ** 0.5
        
        if 'outcomes' in history and history['outcomes']:
            outcomes = history['outcomes']
            features['failure_rate'] = sum(1 for o in outcomes if not o) / len(outcomes)
            
            # Count flips (pass->fail or fail->pass transitions)
            flips = sum(1 for i in range(len(outcomes)-1) if outcomes[i] != outcomes[i+1])
            features['pass_fail_flip_rate'] = flips / (len(outcomes) - 1) if len(outcomes) > 1 else 0.0
        
        return features
    
    def extract_git_churn(self, repo_path: Path, file_path: Path) -> Dict[str, float]:
        """Extract git churn features for a test file."""
        features = {
            'git_commits_touching': 0.0,
            'git_lines_changed_total': 0.0,
            'git_days_since_last_change': 999.0,
        }
        
        try:
            # Get commit count touching this file
            result = subprocess.run(
                ['git', '-C', str(repo_path), 'log', '--oneline', str(file_path)],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                features['git_commits_touching'] = float(len(result.stdout.strip().split('\n')))
            
            # Get lines changed
            result = subprocess.run(
                ['git', '-C', str(repo_path), 'log', '--numstat', '--pretty=format:', str(file_path)],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0:
                lines_added = 0
                lines_deleted = 0
                for line in result.stdout.strip().split('\n'):
                    if line:
                        parts = line.split()
                        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                            lines_added += int(parts[0])
                            lines_deleted += int(parts[1])
                features['git_lines_changed_total'] = float(lines_added + lines_deleted)
            
            # Get last change date
            result = subprocess.run(
                ['git', '-C', str(repo_path), 'log', '-1', '--format=%ct', str(file_path)],
                capture_output=True,
                text=True,
                timeout=5
            )
            if result.returncode == 0 and result.stdout.strip():
                last_change_timestamp = int(result.stdout.strip())
                days_since = (datetime.now().timestamp() - last_change_timestamp) / 86400
                features['git_days_since_last_change'] = float(days_since)
        
        except Exception:
            pass
        
        return features
    
    def parse_junit_xml_files(self, repo_path: Path) -> Dict[str, Dict]:
        """Parse all JUnit XML files to build execution history."""
        junit_data = {}
        
        # Common JUnit XML locations
        patterns = [
            "**/TEST-*.xml",
            "**/surefire-reports/*.xml",
            "**/test-results/**/*.xml",
            "**/build/test-results/**/*.xml",
            "**/target/surefire-reports/*.xml",
        ]
        
        xml_files = []
        for pattern in patterns:
            xml_files.extend(repo_path.rglob(pattern))
        
        for xml_file in xml_files:
            try:
                tree = ET.parse(xml_file)
                root = tree.getroot()
                
                for testcase in root.findall('.//testcase'):
                    name = testcase.get('name', '')
                    classname = testcase.get('classname', '')
                    time = float(testcase.get('time', 0))
                    
                    full_name = f"{classname}.{name}" if classname else name
                    
                    if full_name not in junit_data:
                        junit_data[full_name] = {'times': [], 'outcomes': []}
                    
                    junit_data[full_name]['times'].append(time)
                    
                    # Outcome: pass if no failure/error/skipped
                    failure = testcase.find('failure')
                    error = testcase.find('error')
                    skipped = testcase.find('skipped')
                    
                    junit_data[full_name]['outcomes'].append(
                        failure is None and error is None and skipped is None
                    )
            
            except Exception:
                continue
        
        return junit_data
    
    def extract_all_features(
        self,
        source_code: str,
        test_name: str,
        file_path: Path,
        repo_path: Path,
        junit_data: Optional[Dict] = None
    ) -> Dict[str, float]:
        """Extract all features for a test."""
        features = {}
        
        # Static features (always available)
        features.update(self.extract_static_features(source_code))
        
        # Execution features (if JUnit data available)
        if junit_data:
            features.update(self.extract_execution_features(test_name, junit_data))
        else:
            features.update({
                'execution_time_mean': 0.0,
                'execution_time_std': 0.0,
                'pass_fail_flip_rate': 0.0,
                'failure_rate': 0.0,
            })
        
        # Git churn features (if in git repo)
        try:
            features.update(self.extract_git_churn(repo_path, file_path))
        except:
            features.update({
                'git_commits_touching': 0.0,
                'git_lines_changed_total': 0.0,
                'git_days_since_last_change': 999.0,
            })
        
        return features
