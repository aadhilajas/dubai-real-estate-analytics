"""
backend/exceptions.py
-----------------------
Custom application exception classes and FastAPI exception handlers.

Usage in routes:
    raise ModelNotReadyError("Model has not been loaded yet.")
    raise PropertyNotFoundError(property_id)

These exceptions are caught at the app level by the registered handlers
and converted to structured JSON error responses.
"""

from __future__ import annotations

import logging
import uuid

from fastapi import Request, status
from fastapi.responses import JSONResponse

log = logging.getLogger("backend.exceptions")


# ─────────────────────────────────────────────────────────────────────────────
# Custom exception classes
# ─────────────────────────────────────────────────────────────────────────────


class AppBaseException(Exception):
    """Base class for all application-level exceptions."""
    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    error_code:  str = "INTERNAL_ERROR"

    def __init__(self, message: str, detail: str | None = None) -> None:
        self.message = message
        self.detail  = detail or message
        super().__init__(message)


class ModelNotReadyError(AppBaseException):
    """Raised when a prediction is requested but the model is not loaded."""
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code  = "MODEL_NOT_READY"


class InferenceError(AppBaseException):
    """Raised when model inference fails."""
    status_code = status.HTTP_502_BAD_GATEWAY
    error_code  = "INFERENCE_ERROR"


class PropertyNotFoundError(AppBaseException):
    """Raised when a requested property_id does not exist in the DB."""
    status_code = status.HTTP_404_NOT_FOUND
    error_code  = "PROPERTY_NOT_FOUND"

    def __init__(self, property_id: uuid.UUID | str) -> None:
        super().__init__(
            message=f"Property '{property_id}' not found.",
            detail=f"No property record exists with id={property_id}",
        )


class PredictionNotFoundError(AppBaseException):
    """Raised when a requested prediction_id does not exist."""
    status_code = status.HTTP_404_NOT_FOUND
    error_code  = "PREDICTION_NOT_FOUND"

    def __init__(self, prediction_id: uuid.UUID | str) -> None:
        super().__init__(
            message=f"Prediction '{prediction_id}' not found.",
        )


class DatabaseError(AppBaseException):
    """Raised when a database operation fails unexpectedly."""
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code  = "DATABASE_ERROR"


class ValidationError(AppBaseException):
    """Raised for business-logic validation failures (distinct from Pydantic)."""
    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
    error_code  = "VALIDATION_ERROR"


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI exception handlers
# ─────────────────────────────────────────────────────────────────────────────


async def app_exception_handler(
    request: Request,
    exc: AppBaseException,
) -> JSONResponse:
    """
    Catch all ``AppBaseException`` subclasses and convert to a structured JSON
    error response.

    Response body:
        {
          "error":   "MODEL_NOT_READY",
          "message": "Model has not been loaded yet.",
          "path":    "/api/v1/predict"
        }
    """
    log.warning(
        "AppException [%s %s]: %s",
        exc.error_code,
        request.url.path,
        exc.message,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error":   exc.error_code,
            "message": exc.message,
            "path":    str(request.url.path),
        },
    )


async def unhandled_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """
    Catch-all for any unhandled Python exception.
    Returns a generic 500 to the client while logging the full traceback.
    """
    log.exception(
        "Unhandled exception on %s %s",
        request.method,
        request.url.path,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error":   "INTERNAL_SERVER_ERROR",
            "message": "An unexpected error occurred. Please try again later.",
            "path":    str(request.url.path),
        },
    )


def register_exception_handlers(app) -> None:
    """
    Register all custom exception handlers on the FastAPI application.

    Called from ``backend/main.py`` during app creation.
    """
    app.add_exception_handler(AppBaseException, app_exception_handler)
    app.add_exception_handler(Exception,        unhandled_exception_handler)
