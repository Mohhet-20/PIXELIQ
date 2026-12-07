# Licence scope and third-party material

The MIT licence in [LICENSE](LICENSE) covers the original PIXELIQ source code and documentation written for
this project: the Python, TypeScript, CSS, HTML and shell code, configuration, tests, and the text of the
documentation and reports. It does not cover the material below, which keeps its own terms. Nothing in this
repository grants rights in third-party material beyond what its own licence allows.

## Not covered by the MIT licence

| Material | Location | Terms |
|---|---|---|
| Trained model and feature references | `ml/artifacts/` | Learned from openly licensed Wikimedia Commons photographs, most of them CC BY or CC BY-SA. How those licences apply to the trained model has not been determined, so these files are **excluded from the MIT grant** and no licence is granted for them here. |
| Training source list | `ml/source_lists/wikimedia_commons_qi.jsonl` | Titles, descriptions, authors and licence data of Wikimedia Commons files, copied from Wikimedia Commons. Each entry names its file's licence and attribution; the photographs themselves are not in this repository. |
| Sample images | `samples/images/` | Derived from photographs released under CC0 on Wikimedia Commons; sources in [samples/ATTRIBUTION.md](samples/ATTRIBUTION.md). |
| Failure-example thumbnails | `docs/failure-examples/` | Derived from public-domain and CC0 photographs on Wikimedia Commons; sources in [docs/failure-examples.md](docs/failure-examples.md). |
| Screenshots | `docs/screenshots/` | Show the PIXELIQ interface with the CC0 sample images above; those photographs keep their CC0 status. |
| LIVE evaluation results | `ml/reports/live_evaluation.*` | PIXELIQ's outputs on the LIVE Image Quality Assessment Database Release 2, Copyright (c) 2005 The University of Texas at Austin. The database is not included and must be obtained from its authors under their terms: H. R. Sheikh, Z. Wang, L. Cormack and A. C. Bovik, "LIVE Image Quality Assessment Database Release 2", http://live.ece.utexas.edu/research/quality. |
| Software dependencies | `ml/requirements.txt`, `backend/requirements.txt`, `frontend/package.json`, the Docker base images | Installed separately and not part of this repository; each is used under its own licence. |

The interface uses no third-party fonts or icon sets: its icons are drawn in the project's own source code.
