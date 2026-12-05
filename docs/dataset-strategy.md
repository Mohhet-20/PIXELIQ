# PIXELIQ — Dataset Strategy (superseded)

The Phase 0 dataset plan has been implemented in Phase 1. To avoid two overlapping documents, the authoritative
description now lives in **[dataset-engineering.md](dataset-engineering.md)**. It covers sources, licensing,
degradation algorithms, severity bands, labels, metadata schema, splitting, leakage prevention, reproduction
commands and limitations.

Plan items that changed during implementation (reasons in `dataset-engineering.md`):

| Phase 0 plan | Implemented |
|---|---|
| DIV2K preferred source | Wikimedia Commons "Quality images" with per-image open licences; DIV2K rejected as default (academic-only licence) |
| Compound "≥ 3 severe degradations" labelled as corruption | Compound degradation is labelled per component; `corruption` is reserved for structural data damage |
| Split by source image | Split by **group** (photographer) so that one author's series cannot span splits |
| Scale-augmentation subset (degrade at 1.5–2×) | Deferred; all degradations at the canonical 1024-px resolution |
| `ml/data/` working directory | `ml/datasets/` (git-ignored) |

Still planned (Phase 7): a small self-captured, manually labelled **real-world** test set, used once and
never for tuning. Optionally also a MOS dataset (KonIQ-10k / CLIVE), if its licence permits.
