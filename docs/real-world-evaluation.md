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
- **Production run without labels.** The service was run on all 58 photographs with controlled variants
  (formats, orientation, re-encoding); behaviour and findings, not accuracy, in §8.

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

With three or more annotators (up to five), labels are combined by strict majority: a defect counts as present
when more than half of the annotators mark it, absent when more than half do not, and otherwise the image is a
disagreement for that defect. With two annotators this is the rule above.

### 4.1 Labelling with the local annotation tool

`backend/scripts/annotate.py` shows one image at a time in the browser, from this computer only
(`127.0.0.1`), and writes the labels to the annotator's CSV sheet after every save. It never loads the model and
shows no prediction or score, so it keeps rule 2.

```bash
.venv/Scripts/python backend/scripts/annotate.py --images evaluation/real-world/images \
    --annotator P1 --sheet evaluation/real-world/annotations_P1.csv
# open http://127.0.0.1:8765 ; Ctrl+C stops the server; run it again later to continue where you stopped
```

- **One sheet per person, one person per session.** The second annotator runs the same command with their own
  code and sheet (for example `P2` and `annotations_P2.csv`) and does not look at the first annotator's sheet.
- **Nothing is pre-filled.** An image is saved only when all six defects and the overall quality have been
  chosen. "No visible defects" sets all six to `none` in one click, which is still the annotator's decision.
- **Existing sheets are safe.** The tool refuses any sheet in the original 13-column layout, including the
  blank `annotations_A.csv` and `annotations_B.csv`, and any sheet written for another annotator; it never
  changes them. Codes starting with `AI` are refused: the tool records human labels only.
- Keys: ← and → move between images when the focus is outside the form; Ctrl+Enter saves and moves on.

The tool's sheets add four columns after `notes`. The evaluation script accepts either layout.

| Column | Values |
|---|---|
| `group` | where the image comes from: `phone`, `web`, `camera`, `screenshot` or `other` (results are also reported per group) |
| `uncertain` | the labels the annotator was unsure of, separated by `;` (for example `blur;overall_quality`); results are also reported without them |
| `localized_defect` | a defect, rated above `none`, that is confined to part of the image; empty otherwise |
| `localized_tiles` | the tiles of the 4 × 4 grid where it is visible, numbered 0–15 row by row, separated by `;` |

### 4.2 What you need to collect and label

These steps need real photographs and real people. Nothing in the repository can replace them, and no label,
result or accuracy figure has been produced for them.

1. **Images.** At least 60 for a pilot, 200 or more for an evaluation (the shot list in §3), in
   `evaluation/real-world/images/`, chosen without running PIXELIQ. Spread them over the four groups: phone
   photographs, images saved from the web or messaging apps, camera photographs and, as a separate group,
   screenshots (the model was not trained on screenshots; keep them so that the failure is measured, and report
   them apart). Record the source and licence of each.
2. **Two or three annotators** who have not seen PIXELIQ's output on these images. Each reads §4 (severity
   guide) and labels every image with the tool, independently.
3. **Localized defects.** Where a defect covers only part of an image, mark it and its tiles. These images are
   the only real-world test of the regional maps and flags (`ml/reports/localization.md` is synthetic).
4. **Check, then evaluate once** (§5). Optionally write the majority labels with `--consensus` to look at the
   disagreements before evaluating.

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

With sheets from the annotation tool, pass them the same way (`--annotations
evaluation/real-world/annotations_P1.csv --annotations evaluation/real-world/annotations_P2.csv`); step 1 is then
not needed. `--consensus evaluation/real-world/consensus.csv` writes the majority labels without running the
model, and never overwrites a file.

The report gives, per defect, precision, recall and F1 with 95 % intervals (Wilson; bootstrap over images for
F1), the Brier score, ECE and a reliability table; for overall quality, the confusion matrix, per-class
precision, recall and F1, macro F1, accuracy, Brier score and top-label ECE; then the same per image group, on
the labels no annotator marked as uncertain, and, for localized defects, how often a regional flag or the
related map's extreme tile falls in the marked tiles.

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
- **Independence is limited.** The AI model that labelled the photographs had also been used as a coding
  assistant during PIXELIQ's development, so it is not independent of the project. Before labelling it had
  seen the project's aggregate reports, including the stress test showing that the model flags JPEG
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

## 8. Production inference run on the 58 photographs (no labels needed)

`python backend/scripts/real_world_inference.py` (2026-12-06) posts every photograph to a real uvicorn server,
reads each result back from the history and compares it with variants of the same photograph whose effect is
known in advance. Aggregates: [`ml/reports/real_world_inference.md`](../ml/reports/real_world_inference.md);
per-image results stay in the git-ignored `evaluation/real-world/results_inference/`. It uses no labels, so it
measures how the service behaves on these files, **not** how accurate it is.

**Service behaviour: no defect found.** All 58 were accepted and analysed; reported dimensions matched the files;
the history returned exactly the uploaded result for all 58. The files carry no EXIF at all (WhatsApp removes
it), so orientation was tested on a variant: the same pixels stored rotated by 90° with EXIF orientation 6 gave
the identical prediction (largest probability change 0) and the correct displayed size for all 58. Lossless
PNG and lossless WebP copies of the decoded pixels also gave identical predictions.

**What the model says.** ACCEPTABLE 23, DEGRADED 30, DEFECTIVE 5; no defect detected on 35; compression 19,
blur 8, corruption 3, underexposure 2, overexposure 1, noise 0; reliability `supported` on all 58.

**Compression is extrapolated on every photograph.** All 58 files have the same quantisation tables, an
estimated JPEG quality of 75 (IJG table fit). The generator never labels qualities 46–87 (`ml/configs/dataset.toml`),
so this is exactly the gap the stress test probes, where the compression head moves from mostly absent (q80)
to mostly present (q60) (`ml/reports/stress_test.md`). On these photographs its probability is spread across
the whole range (deciles 0.00 … 1.00), and 19 cross the threshold. Those 19 decisions are not wrong or right
by any label: they reflect an encoding quality the model was not trained to judge. The controlled re-encodes
behave as expected: at quality 40 and 20 (inside the training's mild and moderate bands) compression is
detected on 58 of 58; at quality 95 every decision equals the original's, because re-encoding at a higher
quality does not remove the existing blocking.

**Corruption detections.** Three photographs are flagged as corrupted: two camera photographs of screens
(moiré, a dark cinema surround) and one ordinary well-lit photograph of food. On visual inspection (by an AI model,
not a ground truth) none shows band loss, shuffled blocks, a dropped channel or truncation. The screen photos
are content outside the training data that the reliability rule does not catch; the food photograph is a plain
false positive.

**Latency depends on the machine and its power state.** In the reported run, server processing took 1118 ms
per photograph at the median (p95 1435 ms; `ml/reports/real_world_inference.md`). These are not benchmark
figures; `architecture.md` §9 describes how to measure latency.

**Improvements.**
- *Report the JPEG quality gap without touching the model:* **implemented** (decision #38, §9).
- *Label the gap* (not implemented): give qualities 46–87 a defined label and retrain. This changes the dataset definition,
  invalidates the frozen model's test evidence and needs a new, untouched test split; it should only follow
  a human decision on where "compression" begins, ideally informed by human labels of real photographs.
- *Screens and moiré* (not implemented): add camera-photographed screens to the reference data used by the
  reliability rule, so such images are reported as out of distribution rather than corrupted. No labelled
  screen photographs exist to build or check such a rule.

## 9. JPEG reliability warning and the corruption detections (2026-12-06)

**JPEG quality.** Every one of the 58 files carries exactly the libjpeg quality-75 luminance table, read from
the file (`ml/reports/jpeg_reliability.md`), and the training never contained qualities 46–87. On real JPEG
uploads of the 90 clean validation images at 1280 px, the share with compression detected went from 1 % at
quality 88 to 8 % (80), 13 % (75), 30 % (70) and 72 % (60), and the share classified ACCEPTABLE from 90 % to
13 %: in this range the outputs depend on details the model was not trained to judge. The feature-range rule
did not notice (54 of the 58 photographs had no feature outside its range).

Since decision #38 such files get the warning condition `jpeg_quality_between_training_bands`: reliability
`limited`, and an "Uncertain" note on the compression card. **No prediction changes**: the same 19 photographs
are still flagged as compression, with the same probabilities. Before: 58 `supported`; after: 58 `limited`.
Compared image by image, every probability, decision, severity and regional flag of the 58 originals and their
348 variants is identical before and after. The lossless PNG/WebP
copies and the re-encodes at quality 95, 40 and 20 carry no gap tables and stay `supported`; the quality-40
and -20 re-encodes are still detected as compressed on 58 of 58. The quality-95 re-encode still contains the
original's quality-75 blocking but is not flagged: the check sees only the last encoding.
Quality 45 and below raises no warning and stays detected (93–100 % at 1024 and 1280 px). This makes the
uncertainty visible; it does not make the compression results more accurate, and without human labels no
accuracy change can be claimed.

**The three corruption detections.** The per-image sensitivity (each evidence feature replaced by its median
in clean training images) shows what drove each one:

| Photograph | Driving measurement | Value (clean training 95th percentile) | Presence with that value reset |
|---|---|---|---|
| ordinary food photograph | `corrupt_dead_channel_fraction`: pixels with a channel ≤ 2 | 0.140 (0.044) | 0.74 → 0.24, below the 0.40 threshold |
| photograph of a cinema screen, black surround | `corrupt_longest_uniform_run`: longest run of uniform rows | 0.31 (0.031) | 0.74 → 0.00 |
| photograph of a screen with moiré | `corrupt_row_activity_jump_ratio`: abrupt change of row detail | 2.24 (1.03) | 0.88 → 0.50; with `corrupt_dead_channel_fraction` (0.046) also reset, 0.03 |

The food photograph's strongly saturated orange and red have a near-zero blue channel, which reads as a
dropped channel; the black surround reads as lost bands; the screen's moiré reads as a band of garbage data.
Real channel dropout, band loss and row damage produce the same measurements, and there are no labels to tell
them apart, so neither the prediction nor a warning rule was changed: a rule would be a guess. Instead, the
corruption card's limitations now name these natural causes and point to "Sensitivity to the evidence",
which already shows the responsible measurement for each image.

## 10. Independent third-party benchmark (LIVE Release 2, 2026-12-07)

A public benchmark was evaluated in the meantime: the LIVE Image Quality Assessment Database, Release 2
(UT Austin; 29 scenes, 779 distorted images, human DMOS scores). It is independent of PIXELIQ's data and has
human judgements, but its distortions are applied by software and its labels are distortion types, not
defect annotations. It therefore complements this protocol and does not replace it: real camera defects
still need the human labels described above. Method, licence and results: `docs/evaluation.md` §5 and
`ml/reports/live_evaluation.md`.
