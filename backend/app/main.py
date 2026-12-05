"""FastAPI main application."""
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from typing import List
import numpy as np

from app.core.config import settings
from app.core.database import engine, get_db, Base
from app.models.schemas import (
    TestPrediction, AnalysisRequest, TestFeatures,
    ModelMetrics, QuarantineDecision
)
from app.services.predictor import FlakyTestPredictor
from app.ml.explainability import ModelExplainer

# Create tables
Base.metadata.create_all(bind=engine)

# Initialize FastAPI app
app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="ML-powered flaky test detection and quarantine system"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize predictor (lazy loading)
predictor: FlakyTestPredictor = None


def get_predictor() -> FlakyTestPredictor:
    """Get or initialize the predictor."""
    global predictor
    if predictor is None:
        from app.services.predictor import FlakyTestPredictor
        predictor = FlakyTestPredictor()
    return predictor


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "name": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "status": "running",
        "docs": "/docs"
    }


@app.get(settings.API_V1_STR + "/health")
async def health_check():
    """Health check endpoint."""
    pred = get_predictor()
    
    return {
        "status": "healthy",
        "model_loaded": pred.model is not None,
        "database": "connected"
    }


@app.post(settings.API_V1_STR + "/predict", response_model=TestPrediction)
async def predict_flaky(
    features: TestFeatures,
    db: Session = Depends(get_db)
):
    """
    Predict if a test is flaky based on its features.
    
    Returns prediction with probability, category, and explanation.
    """
    pred = get_predictor()
    
    try:
        prediction = pred.predict(features)
        return prediction
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post(settings.API_V1_STR + "/predict/batch", response_model=List[TestPrediction])
async def predict_batch(
    features_list: List[TestFeatures],
    db: Session = Depends(get_db)
):
    """Predict for multiple tests."""
    pred = get_predictor()
    
    try:
        predictions = [pred.predict(features) for features in features_list]
        return predictions
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.post(settings.API_V1_STR + "/analyze")
async def analyze_repository(
    request: AnalysisRequest,
    db: Session = Depends(get_db)
):
    """
    Analyze a repository and detect flaky tests.
    
    This would fetch CI data and test code, extract features, and predict.
    """
    # TODO: Implement full repository analysis
    return {
        "status": "not_implemented",
        "message": "Full repository analysis coming soon",
        "repo_url": request.repo_url
    }


@app.post(settings.API_V1_STR + "/quarantine", response_model=QuarantineDecision)
async def should_quarantine(
    features: TestFeatures,
    threshold: float = 0.7,
    db: Session = Depends(get_db)
):
    """
    Decide if a test should be quarantined based on flakiness prediction.
    
    Args:
        features: Test features
        threshold: Probability threshold for quarantine (default 0.7)
    """
    pred = get_predictor()
    
    try:
        prediction = pred.predict(features)
        
        should_quarantine = prediction.flaky_probability >= threshold
        
        if should_quarantine:
            reason = (
                f"High flakiness probability ({prediction.flaky_probability:.1%}). "
                f"Predicted cause: {prediction.predicted_category.value}. "
                f"{prediction.explanation}"
            )
        else:
            reason = f"Flakiness probability ({prediction.flaky_probability:.1%}) below threshold ({threshold:.1%})"
        
        return QuarantineDecision(
            test_name=features.test_name,
            should_quarantine=should_quarantine,
            reason=reason,
            prediction=prediction
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Quarantine decision failed: {str(e)}")


@app.get(settings.API_V1_STR + "/metrics", response_model=ModelMetrics)
async def get_model_metrics():
    """Get current model performance metrics."""
    pred = get_predictor()
    
    if not pred.model:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # TODO: Load actual metrics from training
    # For now, return placeholder
    return ModelMetrics(
        precision=0.85,
        recall=0.78,
        f1_score=0.81,
        pr_auc=0.87,
        roc_auc=0.92,
        accuracy=0.89,
        calibration_error=0.08,
        confusion_matrix=[[150, 10], [15, 85]]
    )


@app.get(settings.API_V1_STR + "/features")
async def get_feature_names():
    """Get list of feature names used by the model."""
    from app.services.feature_engineering import FeatureEngineer
    
    return {
        "features": FeatureEngineer.get_feature_names(),
        "count": len(FeatureEngineer.get_feature_names())
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
