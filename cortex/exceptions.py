"""Custom exceptions for the Cortex neural package."""

from utils.helpers import KihanError


class CortexError(KihanError):
    """Base exception for all Cortex-related errors."""


class CortexConfigError(CortexError):
    """Exception raised for configuration and hyperparameter issues in Cortex."""


class CortexValidationError(CortexError):
    """Exception raised for tensor validation, shape, or mask mismatches in Cortex."""
