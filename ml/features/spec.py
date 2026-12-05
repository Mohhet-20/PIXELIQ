"""Feature specification type shared by the feature families and the schema."""

from __future__ import annotations

from dataclasses import dataclass

# Units used in feature specifications.
LUMA = "luma"  # BT.601 luma levels, 0-255 scale
LUMA2 = "luma^2"
LUMA_PER_PX = "luma/px"
LUMA2_PER_PX2 = "(luma/px)^2"
FRACTION = "fraction"  # dimensionless, in [0, 1]
RATIO = "ratio"  # dimensionless, >= 0
BITS = "bits"
EV = "EV"  # photographic stops (log2)
DIMENSIONLESS = "dimensionless"


@dataclass(frozen=True)
class FeatureSpec:
    """One measurement in the feature vector.

    ``name`` is stable across schema versions with the same major version; ``unit`` is one of the
    module-level unit constants; ``description`` states the exact computation.
    """

    name: str
    family: str
    unit: str
    description: str
