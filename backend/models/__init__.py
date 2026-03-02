# backend/models/__init__.py
"""ORM model package — imports all models so SQLAlchemy can register them."""
from backend.models.property import Property
from backend.models.prediction import Prediction

__all__ = ["Property", "Prediction"]
