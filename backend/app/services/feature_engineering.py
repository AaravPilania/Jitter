"""Feature engineering for flaky test detection."""
import re
from typing import List, Dict, Optional
import numpy as np
from collections import defaultdict
from datetime import datetime
from app.models.schemas import TestResult, TestFeatures


class FeatureEngineer:
    """Extract features from test execution history and source code."""
    
    # Patterns for static code analysis
    SLEEP_PATTERNS = [
        r'time\.sleep\(',
        r'Thread\.sleep\(',
        r'await\s+.*\.sleep\(',
        r'setTimeout\(',
        r'setInterval\(',
        r'Task\.Delay\(',
        r'Thread\.Sleep\(',
    ]
    
    TIME_PATTERNS = [
        r'datetime\.now\(',
        r'Date\.now\(',
        r'System\.currentTimeMillis\(',
        r'Clock\.',
        r'time\.time\(',
        r'new\s+Date\(',
        r'DateTime\.Now',
        r'LocalDateTime\.now\(',
    ]
    
    RANDOM_PATTERNS = [
        r'random\.',
        r'Math\.random\(',
        r'Random\(',
        r'faker\.',
        r'uuid\.uuid\d\(',
        r'UUID\.randomUUID\(',
    ]
    
    NETWORK_PATTERNS = [
        r'requests\.',
        r'fetch\(',
        r'axios\.',
        r'http\.',
        r'urllib\.',
        r'HttpClient',
        r'RestTemplate',
        r'@.*Mock.*',
    ]
    
    ASYNC_PATTERNS = [
        r'async\s+def',
        r'async\s+function',
        r'await\s+',
        r'Promise\.',
        r'Task\.',
        r'CompletableFuture',
        r'asyncio\.',
    ]
    
    CONCURRENCY_PATTERNS = [
        r'threading\.',
        r'Thread\(',
        r'multiprocessing\.',
        r'concurrent\.futures',
        r'asyncio\.gather',
        r'Promise\.all\(',
        r'ExecutorService',
        r'@Async',
        r'parallel\(',
    ]
    
    SHARED_STATE_PATTERNS = [
        r'global\s+\w+',
        r'static\s+\w+\s*=',
        r'class\s+\w+:.*\n\s+\w+\s*=',  # Class variables
        r'self\.\w+\s*=.*#.*shared',
        r'@classmethod',
        r'singleton',
    ]
    
    def __init__(self):
        self._compiled_patterns = {
            'sleep': [re.compile(p, re.IGNORECASE) for p in self.SLEEP_PATTERNS],
            'time': [re.compile(p, re.IGNORECASE) for p in self.TIME_PATTERNS],
            'random': [re.compile(p, re.IGNORECASE) for p in self.RANDOM_PATTERNS],
            'network': [re.compile(p, re.IGNORECASE) for p in self.NETWORK_PATTERNS],
            'async': [re.compile(p, re.IGNORECASE) for p in self.ASYNC_PATTERNS],
            'concurrency': [re.compile(p, re.IGNORECASE) for p in self.CONCURRENCY_PATTERNS],
            'shared_state': [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in self.SHARED_STATE_PATTERNS],
        }
    
    def extract_features(
        self,
        test_name: str,
        executions: List[TestResult],
        source_code: Optional[str] = None
    ) -> TestFeatures:
        """Extract all features for a test."""
        
        # Sort executions by timestamp
        sorted_execs = sorted(executions, key=lambda x: x.timestamp)
        
        # Pass/fail pattern features
        flip_rate = self._calculate_flip_rate(sorted_execs)
        consecutive_failures = self._calculate_consecutive_failures(sorted_execs)
        total_executions = len(sorted_execs)
        failure_rate = sum(1 for e in sorted_execs if e.status in ['failed', 'error']) / max(total_executions, 1)
        
        # Timing features
        durations = [e.duration for e in sorted_execs if e.duration > 0]
        duration_mean = np.mean(durations) if durations else 0.0
        duration_std = np.std(durations) if durations else 0.0
        duration_cv = (duration_std / duration_mean) if duration_mean > 0 else 0.0
        
        # Order dependence (compare first runs vs reruns)
        first_run_failure_rate = self._calculate_first_run_failure_rate(sorted_execs)
        rerun_pass_rate = self._calculate_rerun_pass_rate(sorted_execs)
        
        # Static code features
        static_features = self._analyze_source_code(source_code) if source_code else {}
        
        # Complexity metrics
        test_length = len(source_code) if source_code else 0
        cyclomatic_complexity = self._estimate_cyclomatic_complexity(source_code) if source_code else 0
        
        return TestFeatures(
            test_name=test_name,
            flip_rate=flip_rate,
            consecutive_failures=consecutive_failures,
            total_executions=total_executions,
            failure_rate=failure_rate,
            duration_mean=duration_mean,
            duration_std=duration_std,
            duration_cv=duration_cv,
            first_run_failure_rate=first_run_failure_rate,
            rerun_pass_rate=rerun_pass_rate,
            has_sleep=static_features.get('has_sleep', False),
            has_time_dependency=static_features.get('has_time_dependency', False),
            has_random=static_features.get('has_random', False),
            has_network_call=static_features.get('has_network_call', False),
            has_async=static_features.get('has_async', False),
            has_concurrency=static_features.get('has_concurrency', False),
            has_shared_state=static_features.get('has_shared_state', False),
            test_length=test_length,
            cyclomatic_complexity=cyclomatic_complexity,
        )
    
    def _calculate_flip_rate(self, executions: List[TestResult]) -> float:
        """Calculate how often test results flip between consecutive runs on same commit."""
        if len(executions) < 2:
            return 0.0
        
        # Group by commit SHA
        by_commit = defaultdict(list)
        for exec in executions:
            by_commit[exec.commit_sha].append(exec)
        
        total_flips = 0
        total_pairs = 0
        
        for commit_execs in by_commit.values():
            if len(commit_execs) < 2:
                continue
            
            # Sort by timestamp
            sorted_execs = sorted(commit_execs, key=lambda x: x.timestamp)
            
            for i in range(len(sorted_execs) - 1):
                current_pass = sorted_execs[i].status == 'passed'
                next_pass = sorted_execs[i + 1].status == 'passed'
                
                if current_pass != next_pass:
                    total_flips += 1
                total_pairs += 1
        
        return total_flips / max(total_pairs, 1)
    
    def _calculate_consecutive_failures(self, executions: List[TestResult]) -> int:
        """Calculate max consecutive failures."""
        if not executions:
            return 0
        
        max_consecutive = 0
        current_consecutive = 0
        
        for exec in executions:
            if exec.status in ['failed', 'error']:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0
        
        return max_consecutive
    
    def _calculate_first_run_failure_rate(self, executions: List[TestResult]) -> float:
        """Calculate failure rate on first run per commit (order dependence indicator)."""
        # Group by commit
        by_commit = defaultdict(list)
        for exec in executions:
            by_commit[exec.commit_sha].append(exec)
        
        first_runs = []
        for commit_execs in by_commit.values():
            if commit_execs:
                sorted_execs = sorted(commit_execs, key=lambda x: x.timestamp)
                first_runs.append(sorted_execs[0])
        
        if not first_runs:
            return 0.0
        
        failures = sum(1 for e in first_runs if e.status in ['failed', 'error'])
        return failures / len(first_runs)
    
    def _calculate_rerun_pass_rate(self, executions: List[TestResult]) -> float:
        """Calculate how often failed tests pass on rerun (classic flaky indicator)."""
        # Group by commit
        by_commit = defaultdict(list)
        for exec in executions:
            by_commit[exec.commit_sha].append(exec)
        
        rerun_after_failure = 0
        pass_after_failure = 0
        
        for commit_execs in by_commit.values():
            if len(commit_execs) < 2:
                continue
            
            sorted_execs = sorted(commit_execs, key=lambda x: x.timestamp)
            
            for i in range(len(sorted_execs) - 1):
                if sorted_execs[i].status in ['failed', 'error']:
                    rerun_after_failure += 1
                    if sorted_execs[i + 1].status == 'passed':
                        pass_after_failure += 1
        
        return pass_after_failure / max(rerun_after_failure, 1)
    
    def _analyze_source_code(self, source_code: str) -> Dict[str, bool]:
        """Analyze source code for static flaky indicators."""
        if not source_code:
            return {}
        
        features = {}
        
        for feature_name, patterns in self._compiled_patterns.items():
            features[f'has_{feature_name}'] = any(
                pattern.search(source_code) for pattern in patterns
            )
        
        return features
    
    def _estimate_cyclomatic_complexity(self, source_code: str) -> int:
        """Rough estimate of cyclomatic complexity."""
        if not source_code:
            return 0
        
        # Simple heuristic: count decision points
        decision_keywords = [
            r'\bif\b', r'\belif\b', r'\belse\b',
            r'\bfor\b', r'\bwhile\b',
            r'\band\b', r'\bor\b',
            r'\bcase\b', r'\bcatch\b', r'\bexcept\b',
            r'\?\s*.*\s*:', # Ternary
        ]
        
        complexity = 1  # Base complexity
        for keyword_pattern in decision_keywords:
            matches = re.findall(keyword_pattern, source_code, re.IGNORECASE)
            complexity += len(matches)
        
        return complexity
    
    def to_feature_vector(self, features: TestFeatures) -> np.ndarray:
        """Convert TestFeatures to numpy array for ML models."""
        return np.array([
            features.flip_rate,
            features.consecutive_failures,
            features.failure_rate,
            features.duration_mean,
            features.duration_std,
            features.duration_cv,
            features.first_run_failure_rate,
            features.rerun_pass_rate,
            float(features.has_sleep),
            float(features.has_time_dependency),
            float(features.has_random),
            float(features.has_network_call),
            float(features.has_async),
            float(features.has_concurrency),
            float(features.has_shared_state),
            np.log1p(features.test_length),
            features.cyclomatic_complexity,
        ])
    
    @staticmethod
    def get_feature_names() -> List[str]:
        """Get ordered list of feature names."""
        return [
            'flip_rate',
            'consecutive_failures',
            'failure_rate',
            'duration_mean',
            'duration_std',
            'duration_cv',
            'first_run_failure_rate',
            'rerun_pass_rate',
            'has_sleep',
            'has_time_dependency',
            'has_random',
            'has_network_call',
            'has_async',
            'has_concurrency',
            'has_shared_state',
            'log_test_length',
            'cyclomatic_complexity',
        ]
