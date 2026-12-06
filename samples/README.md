# Sample images

Nine images to try PIXELIQ with, and one invalid file. Upload them in the UI, or:

```powershell
curl.exe -F "file=@samples/images/02_blur.png" http://127.0.0.1:8000/api/v1/analyze
```

| File | Applied degradation (pipeline label) |
|---|---|
| `images/01_clean.png` | none |
| `images/02_blur.png` | blur |
| `images/03_underexposure.png` | underexposure |
| `images/04_overexposure.png` | overexposure |
| `images/05_noise.png` | noise |
| `images/06_compression.png` | JPEG compression (stored as PNG after compressing) |
| `images/07_corruption.png` | pixel-level corruption |
| `images/08_compound.png` | underexposure, noise and compression |
| `images/09_clean_second_source.png` | none (a second photograph) |
| `invalid/not_an_image.jpg` | a text file with a `.jpg` name; the API answers 415 `UNSUPPORTED_MEDIA_TYPE` |

## Where they come from

- They are files the Phase 1 dataset pipeline generated (`ml.scripts.generate_degradations`), copied
  unchanged. Each one's operations, parameters, measured effect, labels and seed are in `manifest.json`.
- They come from the **test split**, so the model never saw these images or their source photographs during
  training or model selection.
- Both source photographs are **CC0** on Wikimedia Commons. Authors and links are in `ATTRIBUTION.md`.
- The labels describe the synthetic degradation that was applied, not a human judgement of quality.

## What the model says about them

`predictions.md` lists the frozen model's output for every sample next to its label, including its mistakes.
For example, blur is also detected on the underexposure and compression samples, and overexposure severity
is predicted one level lower than applied. Nine images demonstrate the outputs; they are not an evaluation.
See `ml/reports/` for that.

## Regenerating

```powershell
.venv\Scripts\python -m ml.scripts.build_samples          # needs the local dataset in ml/datasets
.venv\Scripts\python backend\scripts\analyze_samples.py    # re-records predictions.json and predictions.md
```

`backend/tests/test_samples.py` checks the hashes, the licences and the split. It also checks that
`predictions.json` still matches what the frozen model outputs.
