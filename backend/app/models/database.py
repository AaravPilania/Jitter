from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, Text, JSON
from sqlalchemy.sql import func
from app.core.database import Base


class Test(Base):
    """Test table storing test metadata."""
    __tablename__ = "tests"
    
    id = Column(Integer, primary_key=True, index=True)
    test_name = Column(String, unique=True, index=True, nullable=False)
    class_name = Column(String, nullable=True)
    file_path = Column(String, nullable=True)
    repo_url = Column(String, nullable=True)
    
    # Aggregated stats
    total_executions = Column(Integer, default=0)
    total_failures = Column(Integer, default=0)
    failure_rate = Column(Float, default=0.0)
    
    # Flaky prediction
    is_flaky = Column(Boolean, default=False)
    flaky_probability = Column(Float, default=0.0)
    predicted_category = Column(String, nullable=True)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    

class TestExecution(Base):
    """Test execution history."""
    __tablename__ = "test_executions"
    
    id = Column(Integer, primary_key=True, index=True)
    test_name = Column(String, index=True, nullable=False)
    status = Column(String, nullable=False)
    duration = Column(Float, nullable=False)
    commit_sha = Column(String, index=True, nullable=False)
    build_id = Column(String, index=True, nullable=False)
    failure_message = Column(Text, nullable=True)
    
    timestamp = Column(DateTime(timezone=True), nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class TestFeatureCache(Base):
    """Cached feature vectors for tests."""
    __tablename__ = "test_features"
    
    id = Column(Integer, primary_key=True, index=True)
    test_name = Column(String, unique=True, index=True, nullable=False)
    features = Column(JSON, nullable=False)
    
    # Static code features
    has_sleep = Column(Boolean, default=False)
    has_time_dependency = Column(Boolean, default=False)
    has_random = Column(Boolean, default=False)
    has_network_call = Column(Boolean, default=False)
    has_async = Column(Boolean, default=False)
    has_concurrency = Column(Boolean, default=False)
    has_shared_state = Column(Boolean, default=False)
    
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class Prediction(Base):
    """Stored predictions for tests."""
    __tablename__ = "predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    test_name = Column(String, index=True, nullable=False)
    flaky_probability = Column(Float, nullable=False)
    predicted_category = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    feature_importance = Column(JSON, nullable=False)
    model_version = Column(String, nullable=False)
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
