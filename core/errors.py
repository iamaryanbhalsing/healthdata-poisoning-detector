"""Custom exceptions for the prototype."""


class IngestError(Exception):
    """Raised when an uploaded file cannot be ingested."""


class SchemaError(Exception):
    """Raised when schema mapping or validation fails."""


class ModelNotReadyError(Exception):
    """Raised when a scoring model artifact is missing or invalid."""
