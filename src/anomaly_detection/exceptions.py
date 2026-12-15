"""Custom exceptions for Module 4: AI-Based Weather Anomaly Detection."""


class AnomalyDetectionError(Exception):
    """Base exception for all Module 4 anomaly detection errors."""


class AnomalyInputValidationError(AnomalyDetectionError):
    """Raised when Module 3 input features are missing or invalid."""


class ModelTrainingError(AnomalyDetectionError):
    """Raised when model training or chronological splitting fails."""


class ModelPredictionError(AnomalyDetectionError):
    """Raised when prediction or model loading fails."""
