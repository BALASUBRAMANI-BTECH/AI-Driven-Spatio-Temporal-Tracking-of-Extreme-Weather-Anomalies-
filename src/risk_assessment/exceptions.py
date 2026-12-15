"""Custom exceptions for Module 7: Weather Risk Assessment and Alert Generation."""


class RiskAssessmentError(Exception):
    """Base exception for all Module 7 errors."""


class RiskInputValidationError(RiskAssessmentError):
    """Raised when input data from Modules 4-6 is missing or invalid."""


class AlertManagementError(RiskAssessmentError):
    """Raised when alert creation, update, or lookup fails."""


class NotificationError(RiskAssessmentError):
    """Raised when notification dispatch encounters an unrecoverable error."""
