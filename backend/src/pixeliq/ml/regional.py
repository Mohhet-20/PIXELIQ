"""Regional measurement maps and "unusual region" flags for one analysis.

The maps are the Phase 2 per-tile measurements (``ml/regional/maps.py``); the flags compare each tile with
thresholds set on clean training images (``ml/reference/regional.py``, artifact
``ml/artifacts/reference/regional_reference.json``). Both are measurements: they are not model inputs, they
do not change any prediction, and they are not a learned localisation of defects.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ml.data_engineering.fileio import read_json
from ml.features.context import AnalysisContext
from ml.features.preprocessing import PreparedImage
from ml.features.schema import schema_fingerprint
from ml.reference.regional import REGIONAL_REFERENCE_FORMAT_VERSION, RULES, RULES_BY_NAME, flagged_tiles
from ml.regional.maps import GRID, MAP_NAMES, MAP_SPECS, regional_maps
from pixeliq.core.errors import ModelLoadError
from pixeliq.schemas.analysis import RegionalAnalysis, RegionalFlag, RegionalMap, RegionalRule

REGIONAL_NOTES = (
    "Regional maps are measurements of the image, computed per tile of a 4x4 grid. They are not inputs to "
    "the model and do not change any prediction.",
    "A flagged tile has a measurement more extreme than in 99 % of clean training images. It is not a "
    "detected defect: a dark doorway or a white sky can be flagged, and a defective region may not be.",
    "The model was trained on whole-image degradations. On synthetic local defects, the related map's most "
    "extreme tile lay inside the defect in 61-100 % of images, but flags marked only 0-42 % of them "
    "(docs/regional-maps.md); localisation of real local defects has not been measured.",
)


@dataclass(frozen=True)
class RegionalReference:
    thresholds: dict[str, float]
    train_clean_flag_rates: dict[str, float]
    clean_validation_flag_rates: dict[str, float]
    clean_train_tiles: dict[str, dict[str, float]]
    train_clean_any_flag_rate: float

    def analyse(self, prepared: PreparedImage) -> RegionalAnalysis:
        maps = regional_maps(AnalysisContext(prepared.analysis_rgb, native_rgb=prepared.rgb))
        flags = []
        for rule_name, index in flagged_tiles(maps.values, self.thresholds):
            rule = RULES_BY_NAME[rule_name]
            flags.append(RegionalFlag(rule=rule_name, map=rule.map, tile=index, row=index // maps.grid,
                                      col=index % maps.grid, value=maps.values[rule.map][index],
                                      threshold=self.thresholds[rule_name]))
        return RegionalAnalysis(
            grid=maps.grid, analysis_width=maps.width, analysis_height=maps.height,
            tiles=[list(tile) for tile in maps.tiles],
            maps=[RegionalMap(name=spec.name, unit=spec.unit, description=spec.description,
                              feature_link=spec.feature_link, values=list(maps.values[spec.name]),
                              clean_train_tiles=self.clean_train_tiles[spec.name]) for spec in MAP_SPECS],
            rules=[RegionalRule(name=rule.name, map=rule.map, direction=rule.direction, label=rule.label,
                                related_defects=list(rule.related_defects),
                                threshold=self.thresholds[rule.name],
                                train_clean_flag_rate=self.train_clean_flag_rates[rule.name],
                                clean_validation_flag_rate=self.clean_validation_flag_rates[rule.name])
                   for rule in RULES],
            flags=flags,
            train_clean_any_flag_rate=self.train_clean_any_flag_rate,
            clean_validation_any_flag_rate=self.clean_validation_flag_rates["any"],
            notes=list(REGIONAL_NOTES),
        )


def load_regional_reference(path: Path, feature_fingerprint: str) -> RegionalReference:
    if not path.is_file():
        raise ModelLoadError(f"regional reference {path} does not exist; build it with "
                             "python -m ml.scripts.build_regional_reference")
    raw: dict[str, Any] = read_json(path)
    if raw.get("reference_format_version") != REGIONAL_REFERENCE_FORMAT_VERSION:
        raise ModelLoadError(f"regional reference format {raw.get('reference_format_version')!r} is not supported")
    if raw.get("grid") != GRID:
        raise ModelLoadError("regional reference was built for a different tile grid")
    if raw.get("feature_fingerprint") != feature_fingerprint or feature_fingerprint != schema_fingerprint():
        raise ModelLoadError("regional reference was built for a different feature schema")
    try:
        rules = raw["rules"]
        thresholds = {rule.name: float(rules[rule.name]["threshold"]) for rule in RULES}
        train_rates = {rule.name: float(rules[rule.name]["train_clean_flag_rate"]) for rule in RULES}
        clean_validation = raw["validation_flag_rates"]["clean"]
        validation_rates = {name: float(clean_validation[name]) for name in (*thresholds, "any")}
        tiles = {name: {key: float(value) for key, value in raw["maps"][name]["clean_train_tiles"].items()}
                 for name in MAP_NAMES}
        any_rate = float(raw["train_clean_any_flag_rate"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelLoadError(f"regional reference is malformed: {exc}") from exc
    for rule in RULES:
        if rules[rule.name].get("map") != rule.map or rules[rule.name].get("direction") != rule.direction:
            raise ModelLoadError(f"regional reference rule {rule.name} does not match the code")
    return RegionalReference(thresholds=thresholds, train_clean_flag_rates=train_rates,
                             clean_validation_flag_rates=validation_rates, clean_train_tiles=tiles,
                             train_clean_any_flag_rate=any_rate)
