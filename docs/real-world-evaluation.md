# PIXELIQ — Real-world evaluation protocol

**Status: images collected, awaiting human annotation; not yet performed.** Everything PIXELIQ reports about
accuracy comes from synthetic degradations of curated photographs. No real-world result has been produced,
estimated or invented.

**Collected set (2026-12-06).** 58 photographs, below the 60-image pilot of §3, so any result will be reported
as an informal pilot.
- **Source:** the project owner's own phone photographs, sent through WhatsApp. They were therefore re-encoded
  as JPEG, at most 1280 px on the long side, with metadata removed.
- **Selection:** 68 photographs were received. 10 were excluded: 8 screenshots, 1 computer screenshot and 1
  near-duplicate. Images were selected without running PIXELIQ.
- **Content:** food plates (13), indoor scenes (classrooms, lecture halls, library, home), outdoor and campus
  scenes, people, close-ups of objects, night and low-light scenes, and camera photographs of screens.
- **Storage:** the images, the source manifest and the two blank annotation sheets (A and B) are kept locally
  and are ignored by git, because they show people, including children.
- **Not used:** two downloaded datasets were not used. The images.cv "nature" export contained no images. The
  LIVE IQA Release 2 archive is password-protected, and apart from 29 reference images it consists of
  synthetically distorted copies, which this protocol excludes.
- **AI-generated labels (exploratory only).** Because no human annotator was available, an AI model
  labelled the 58 photographs in a separate file. That is not the evaluation this protocol describes; see §7.

## 1. Goal

Measure how the frozen model performs on ordinary photographs with naturally occurring defects, labelled by
people. Compare it with the synthetic test results (`ml/reports/test_evaluation_2.md`), and check whether the
reliability status warns where accuracy drops.

## 2. Rules

1. **No tuning.** Thresholds, calibrators and the model stay frozen. The real-world set is used once, for
   evaluation. If a later model is trained, it needs a new, unseen set.
2. **Labels before predictions.** Annotators label every image before anyone runs PIXELIQ on it, and do not see
   its output.
3. **No fabricated labels.** Every label comes from a person looking at the image. Unclear images are marked
   `exclude = yes` with a note; they are not guessed.
4. **Report everything**: counts, excluded and rejected images, annotator agreement, and every metric with its
   number of positives.
5. **Personal data.** Photos of people, homes or locations are personal data. The images and filled-in
   annotations are ignored by git (`evaluation/real-world/.gitignore`). Only the aggregate report is shared, and
   only with consent.

## 3. Collecting images

- **Target:** at least 200 images, with at least 20 positives per defect where possible (fewer positives give
  very wide uncertainty). Include clean photographs, about a third of the set.
- **Sources:** your own photographs, or openly licensed ones with the licence recorded. Several cameras and
  phones; indoor, outdoor and night scenes.
- **Natural defects:** handheld shake and missed focus; dark and bright scenes; high-ISO noise; heavily
  compressed images from messaging apps or old web pages; truncated or damaged files where available.
- **Do not edit images to create defects.** Synthetic defects are what the model was trained on.
- Formats: JPEG, PNG, WebP or BMP, as uploaded by a user. Keep the original files.
- Do not use images from the PIXELIQ dataset (`ml/datasets/`) or its source list
  (`ml/source_lists/wikimedia_commons_qi.jsonl`). In particular, never use the synthetic test split: it is for
  reporting, not tuning, and it is not real-world data.

**Shot list.** The collection target is 210 images. A category is what you aim for when collecting; the
annotators' labels decide what each image actually shows.

| Category | Target | Typical ways to get it without editing |
|---|---|---|
| Clean, well exposed and sharp | 60 | everyday phone and camera photos in good light |
| Motion blur | 15 | handheld shots in dim light, moving subjects, shots taken from a moving vehicle |
| Missed focus | 10 | close-ups where the camera focused on the background; old autofocus misses |
| Underexposure | 20 | indoor scenes without flash, backlit subjects, dusk |
| Overexposure | 20 | bright sky or snow exposed for shadows, flash too close, sunlit windows |
| Noise | 20 | night and indoor phone photos, high-ISO camera shots, small-sensor cameras |
| Compression | 20 | photos received through messaging apps, images saved from old web pages |
| Corruption | as many as exist | partly downloaded files, damaged memory-card files (keep them unrepaired) |
| Hard negatives | 25 | shallow depth of field with a sharp subject; intentional night, low-key and high-key scenes; black-and-white; film-style grain |

Hard negatives test false alarms. An image can belong to several categories; label all its defects.

**Smallest useful set.** With 60 images (20 clean, 5 per defect category and 15 hard negatives), you can run
the evaluation and look at individual errors. The metrics will have very wide intervals, so report it as a
pilot, not as an accuracy figure.

## 4. Annotation

Use `evaluation/real-world/annotations_template.csv`, one file per annotator (`annotations_A.csv`,
`annotations_B.csv`), one row per image file in `evaluation/real-world/images/`.

| Column | Values |
|---|---|
| `image_file` | file name in the images folder |
| `annotator` | an initial or code, not a full name |
| `source`, `licence` | where the image comes from; its licence or "own photo" |
| `blur` … `corruption` | `none`, `mild`, `moderate` or `severe` |
| `overall_quality` | `ACCEPTABLE`, `DEGRADED` or `DEFECTIVE` |
| `exclude` | `yes` if the image cannot be judged; explain in `notes` |
| `notes` | free text |

**Severity guide**, judged at normal viewing size (the whole image fits the screen):

| Level | Meaning |
|---|---|
| none | not noticeable, or only when zooming in |
| mild | noticeable on a careful look; the image is still usable |
| moderate | obvious; it clearly lowers the image's usefulness |
| severe | dominates the image; content is hard to make out |

- *Blur*: loss of fine detail from motion, focus or smoothing. Intentional background blur (bokeh) with a
  sharp subject is not blur.
- *Under-/overexposure*: the image as a whole is too dark or too bright, or has large areas of lost shadow or
  highlight detail. A night scene that looks right is not underexposed.
- *Noise*: grain or speckles. *Compression*: blockiness, ringing or banding from lossy compression.
  *Corruption*: damage such as missing parts, shifted blocks or wrong colours from a broken file.
- *Overall quality*: ACCEPTABLE = fine for normal use; DEGRADED = usable but visibly impaired; DEFECTIVE =
  unfit for normal use.

Two annotators are recommended. Each labels independently; their agreement (Cohen's kappa) is part of the
result. Where they disagree on a defect, the image is left out of that defect's metrics and counted.

## 5. Running the evaluation

Run these from the repository root, in this order:

```bash
# 1. Put the photographs into evaluation/real-world/images/ (git ignores this folder), then create one blank
#    sheet per annotator, already listing every image. Existing sheets are never overwritten.
.venv/Scripts/python backend/scripts/evaluate_real_world.py --images evaluation/real-world/images --init A,B

# 2. Each annotator fills in their own sheet (any spreadsheet program; save as CSV, UTF-8). Then check the
#    sheets. This does not load the model and analyses nothing, so labels stay blind to the predictions.
.venv/Scripts/python backend/scripts/evaluate_real_world.py --images evaluation/real-world/images \
    --annotations evaluation/real-world/annotations_A.csv \
    --annotations evaluation/real-world/annotations_B.csv --check

# 3. Evaluate, once: the same command without --check.
.venv/Scripts/python backend/scripts/evaluate_real_world.py --images evaluation/real-world/images \
    --annotations evaluation/real-world/annotations_A.csv \
    --annotations evaluation/real-world/annotations_B.csv
```

With a single annotator, use `--init A` and one `--annotations` file. Kappa is then not reported. The script
ignores hidden files and `Thumbs.db`, `desktop.ini` and `.DS_Store`.

The script refuses to run if any image lacks an annotation, an annotation names a missing image, or a value is
invalid. It analyses each image through the same `Analyzer` as the API and records images the service rejects.
It writes `evaluation/real-world/results/real_world_evaluation.md` and `.json`:

- per defect: precision, recall, F1 at the frozen threshold, Brier score, ECE, severity MAE, positives, and
  annotator disagreements;
- overall-quality accuracy;
- reliability-status counts;
- Cohen's kappa between annotators;
- the SHA-256 of every image and annotation file.

`backend/tests/test_real_world_eval.py` tests the script's mechanics on generated images with made-up
annotations. Those tests are not an evaluation.

## 6. Interpreting the result

- Compare each metric with `ml/reports/test_evaluation_2.md`. Expect lower figures: real defects differ from the
  synthetic operators, and the stress test already shows sensitivity to unseen processing
  (`docs/calibration-and-reliability.md`).
- Check whether `limited` or `out_of_distribution` images are the ones with errors. The stress test suggests the
  rule will miss many real-world shifts.
- With 20 positives, a recall of 0.80 (16 of 20) has an exact 95 % interval of about 0.56–0.94. State the counts.

## 7. Exploratory check with AI-generated labels (not a human evaluation)

**This is not the real-world evaluation, and its figures are not human-validated accuracy.** The official status
above is unchanged: the 58 photographs still await human labels (sheets `annotations_A.csv` and
`annotations_B.csv`, untouched and blank).

**What was done (2026-12-06).**
- An AI model, recorded under an annotator code beginning with `AI-`, viewed all 58 photographs and labelled them
  with the schema and severity guide of §4 in `evaluation/real-world/annotations_AI.csv` (git-ignored like the
  other sheets; SHA-256 `f84340983b5df9bfba8b9f27729290e2abb6b381811e322adf8634f4eb4d0a21`). Every row's
  note says the label is AI-generated, and ambiguous cases carry an explanation of the uncertainty.
- The labels were written before PIXELIQ was run on any of these images, without looking at its output.
- **Independence is limited.** The AI annotator is the same assistant that built PIXELIQ. Before labelling it
  had seen the project's aggregate reports, including the stress test showing that the model flags JPEG
  quality 70–60 as compression; it had not seen any prediction for these photographs. Both could bias the
  labels.
- No image was excluded: every photograph could be judged, though several labels are marked uncertain.
- The script was then run with `--label-origin ai`. That option titles the report as exploratory, records
  `"label_origin": "ai"` and `"human_validated": false` in the JSON, writes to
  `evaluation/real-world/results_ai_exploratory/` (git-ignored), refuses to write to the human results folder,
  and refuses annotator codes starting with "AI" when the origin is human.

**AI labels.** 51 ACCEPTABLE, 7 DEGRADED, 0 DEFECTIVE. Defects marked present (mild or worse): blur 11,
underexposure 5, overexposure 6, noise 5, compression 1, corruption 1.

**Agreement of the frozen model with the AI labels** (58 images, all analysed, all `supported`):

| Defect | AI positives | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| blur | 11 | 5 | 3 | 6 | 0.625 | 0.455 | 0.526 |
| underexposure | 5 | 1 | 1 | 4 | 0.500 | 0.200 | 0.286 |
| overexposure | 6 | 0 | 1 | 6 | 0.000 | 0.000 | 0.000 |
| noise | 5 | 0 | 0 | 5 | — | 0.000 | 0.000 |
| compression | 1 | 1 | 18 | 0 | 0.053 | 1.000 | 0.100 |
| corruption | 1 | 0 | 3 | 1 | 0.000 | 0.000 | 0.000 |

Overall-quality agreement 0.483 (28 of 58). Every image was `supported`, so the reliability status gave no
warning on any of them.

**Limitations; read before using any number above.**
- One AI annotator: no inter-annotator agreement, and no check that the AI's judgement matches people's.
- The AI labels are mostly mild and few: 1–11 positives per defect. Intervals are very wide (for example 0 of 6
  overexposure positives has an exact 95 % recall interval of 0–0.46).
- Every photograph went through WhatsApp's JPEG re-encoding. The AI judged compression at normal viewing size
  (§4) and marked it once; the model flags 19 images. That is a disagreement about where "compression" begins,
  not evidence that either is right.
- The set is 58 photographs from one phone, below the 60-image pilot size, with few clear defects.

**What it suggests, with those caveats.** Agreement on mild, naturally occurring defects is far lower than on
the synthetic test split, the model is more sensitive than the AI labeller to compression in re-encoded JPEGs,
and the reliability rule did not flag these images. Only a human-labelled run can confirm or refute this.
