"""Module 4: AI-Based Weather Anomaly Detection package."""

from src.anomaly_detection.anomaly_pipeline import WeatherAnomalyDetectionPipeline
from src.anomaly_detection.anomaly_scoring import AnomalyScorer
from src.anomaly_detection.anomaly_visualization import AnomalyVisualizer
from src.anomaly_detection.exceptions import (
    AnomalyDetectionError,
    AnomalyInputValidationError,
    ModelPredictionError,
    ModelTrainingError,
)
from src.anomaly_detection.isolation_forest import IsolationForestDetector
from src.anomaly_detection.local_outlier_factor import LocalOutlierFactorDetector
from src.anomaly_detection.model_evaluation import ModelEvaluator
from src.anomaly_detection.model_training import (
    AnomalyModelTrainer,
    TrainingBundle,
    predict_new_weather,
)
from src.anomaly_detection.one_class_svm import OneClassSVMDetector
from src.anomaly_detection.severity_classification import (
    SeverityThresholds,
    WeatherSeverityClassifier,
)

__all__ = [
    "AnomalyDetectionError",
    "AnomalyInputValidationError",
    "AnomalyModelTrainer",
    "AnomalyScorer",
    "AnomalyVisualizer",
    "IsolationForestDetector",
    "LocalOutlierFactorDetector",
    "ModelEvaluator",
    "ModelPredictionError",
    "ModelTrainingError",
    "OneClassSVMDetector",
    "SeverityThresholds",
    "TrainingBundle",
    "WeatherAnomalyDetectionPipeline",
    "WeatherSeverityClassifier",
    "predict_new_weather",
]
