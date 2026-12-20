"""Pydantic configuration models for chemical components."""

from typing import Annotated, Literal

from pydantic import Field, NonNegativeInt, PositiveFloat, PositiveInt

from pynoodle.config.base import BaseConfig

VolumeFraction = Annotated[float, Field(gt=0.0, le=1.0)]


class MonomerConfig(BaseConfig):
    """Configuration for a monomer type."""

    id: int = Field(ge=0)
    volume: PositiveFloat


class BlockConfig(BaseConfig):
    """Configuration for a polymer block."""

    monomer_id: NonNegativeInt
    repeat_units: PositiveInt
    segment_length: PositiveFloat


class PointConfig(BaseConfig):
    """Configuration for a point-like species."""

    type: Literal["point"] = "point"
    monomer_id: NonNegativeInt
    phi: VolumeFraction


class PolymerConfig(BaseConfig):
    """Configuration for a polymeric species."""

    type: Literal["polymer"] = "polymer"
    blocks: list[BlockConfig] = Field(min_length=1)
    contour_steps: PositiveInt
    phi: VolumeFraction


SpeciesConfig = Annotated[PointConfig | PolymerConfig, Field(discriminator="type")]
