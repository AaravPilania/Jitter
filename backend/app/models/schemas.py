from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime
from enum import Enum


class FlakyCategory(str, Enum):
    """Root cause categories for flaky tests."""
    TIMING = "timing"
    ORDER_DEPENDENT = "order_dependent"
    NETWORK = "network"
    CONCURRENCY = "concurrency"
    RANDOMNESS = "randomness"
    RESOURCE_LEAK = "resource_leak"
    UNKNOWN = "unknown"


class TestResult(BaseModel):
    """Individual test execution result."""
    test_name: str
    class_name: Optional[str] = None
    status: str  # passed, failed, skipped, error
    duration: float
    failure_message: Optional[str] = None
    commit_sha: str
    build_id: str
    timestamp: datetime
    
    
class TestPrediction(BaseModel):
    """Flaky test prediction result."""
    test_name: str
    flaky_probability: float = Field(..., ge=0.0, le=1.0)
    predicted_category: FlakyCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    feature_importance: Dict[str, float]
    explanation: str
    

class TestFeatures(BaseModel):
    """Engineered features for a test."""
    test_name: str
    
    # Pass/fail patterns
    flip_rate: float = 0.0
    consecutive_failures: int = 0
    total_executions: int = 0
    failure_rate: float = 0.0
    
    # Timing features
    duration_mean: float = 0.0
    duration_std: float = 0.0
    duration_cv: float = 0.0  # coefficient of variation
    
    # Order dependence
    first_run_failure_rate: float = 0.0
    rerun_pass_rate: float = 0.0
    
    # Static code signals
    has_sleep: bool = False
    has_time_dependency: bool = False
    has_random: bool = False
    has_network_call: bool = False
    has_async: bool = False
    has_concurrency: bool = False
    has_shared_state: bool = False
    
    # Complexity metrics
    test_length: int = 0
    cyclomatic_complexity: int = 0
    

class TestHistory(BaseModel):
    """Historical test execution data."""
    test_name: str
    executions: List[TestResult]
    first_seen: datetime
    last_seen: datetime
    total_runs: int
    total_failures: int
    

class AnalysisRequest(BaseModel):
    """Request to analyze tests from a repository."""
    repo_url: str
    branch: str = "main"
    commit_sha: Optional[str] = None
    num_builds: int = 50
    

class QuarantineDecision(BaseModel):
    """Decision to quarantine a test."""
    test_name: str
    should_quarantine: bool
    reason: str
    prediction: TestPrediction
    

class ModelMetrics(BaseModel):
    """Model performance metrics."""
    precision: float
    recall: float
    f1_score: float
    pr_auc: float
    roc_auc: float
    accuracy: float
    calibration_error: float
    confusion_matrix: List[List[int]]
    

class ExperimentResult(BaseModel):
    """Results from an ML experiment."""
    experiment_id: str
    model_name: str
    metrics: ModelMetrics
    hyperparameters: Dict
    feature_set: List[str]
    timestamp: datetime
    notes: str
