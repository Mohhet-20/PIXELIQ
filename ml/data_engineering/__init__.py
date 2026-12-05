"""Reproducible dataset engineering for PIXELIQ.

Pipeline: source ingestion -> screening + de-duplication -> group-aware split -> controlled degradation
-> labelling -> manifest -> validation -> summary report. See docs/dataset-engineering.md.
"""

GENERATOR_PACKAGE_VERSION = "1.0.0"
