"""Shared Pydantic base class for immutable domain values."""

from pydantic import BaseModel, ConfigDict


class Frozen(BaseModel):
    """Immutable, closed-schema model: unknown fields are rejected, instances cannot be mutated."""

    model_config = ConfigDict(frozen=True, extra="forbid")
