# FetalVision

FetalVision contains separate pipelines for three-plane classification, YOLO
structure detection, four-class segmentation, pixel-scale inspection, and a
local Gradio demo. The scripts do not infer undocumented annotation or scale
semantics. Review the reports and complete the mapping files from the actual
dataset before preparing YOLO, segmentation, or millimeter measurements.

## Dataset as supplied

Place the downloaded ZIP files and dataset Readme in `data/raw/`. The supplied
Readme describes archives for Trans-thalamic, Trans-ventricular,
Trans-cerebellum, and diverse fetal head images. It lists original images, CSV
files with pixel sizes in millimeters, and nested exports including YOLO and
segmentation masks. It does not specify CSV column meanings or all annotation
schemas. The local dataset Readme and inspected files are the source of truth.
No predefined train/validation/test split is supplied.

## Environment

Use a Python environment compatible with the versions in `requirements.txt`.
For PyTorch on Apple silicon, install the appropriate PyTorch build for the
local macOS/Python combination before installing the remaining requirements.
The default training settings use modest batches and zero data-loader workers;
you can lower batch sizes or image dimensions for memory-constrained runs.

```sh
python -m pip install -r requirements.txt
```

## Prepare the shared index

Inspect ZIP member names without extracting anything:

```sh
python src/inspect_dataset.py
```

Prepare files under `data/processed/`; this reads archives, extracts into the
processed directory, and writes `file_index.csv` and `summary.json`. It leaves
the original ZIP files in `data/raw/` unchanged. The command refuses to
replace a nonempty output unless `--overwrite` is passed.

```sh
python src/prepare_dataset.py
```

The index records each file's category, output path, source archive, and
member path. Nested archives are represented in `source_archive` using `!`.
These provenance fields are used by downstream code to associate images,
annotations, and CSV rows.

## Plane classification

The three-class task includes outer-archive images whose archive names map to
Trans-thalamic, Trans-cerebellum, or Trans-ventricular. Diverse fetal head
images and nested annotation/export images are excluded from this task. Split
generation groups byte-identical images and likely resized/re-encoded pairs
between regular and original-size archives before assigning train, validation,
and test sets. Perceptual matching is heuristic, so review `splits.json` and
its limitation note.

```sh
python src/make_splits.py
python src/train_plane_classifier.py
python src/evaluate_plane_classifier.py
python src/predict_plane.py path/to/image.png
```

Training creates `models/plane_resnet18_best.pt`; evaluation reports accuracy,
macro precision, recall, F1, and a confusion matrix. The classifier uses
randomly initialized ResNet18 weights and does not download pretrained weights.

## YOLO detection

Build the YOLO dataset from indexed annotation files and the class names in
the actual YOLO export metadata:

```sh
python src/prepare_yolo_dataset.py
```

Review `data/processed_yolo/annotation_report.json` and
`data/processed_yolo/dataset.yaml`. Only matched, validated YOLO detection
rows are included; an existing empty annotation file denotes a negative
image, while images without a matched annotation are excluded. Exact duplicate
images and likely original-size/regular variants are grouped for splitting.
The latter uses a perceptual hash and is heuristic. Training uses the small
model and settings in `configs/fetal_yolo.yaml` (MPS when available, otherwise
CPU, batch 4 by default):

```sh
python src/train_yolo.py
python src/evaluate_yolo.py
python src/predict_yolo.py path/to/image.png
```

Training saves best weights at
`runs/fetal_yolo/train/weights/best.pt`. Evaluation writes precision, recall,
mAP@0.5, and mAP@0.5:0.95 to `results/yolo_metrics.json` by default.

## Segmentation

First inspect candidate masks and proposed image correspondences:

```sh
python src/make_splits.py
python src/inspect_segmentation_masks.py
```

Review `data/processed/segmentation_inspection.json`. Then edit
`configs/segmentation_mask_mapping.json`: select the actual masks, map every
observed pixel value explicitly to Background, Brain, CSP, or Lateral
ventricles, and add pair overrides when a proposed image match is wrong or
ambiguous. The preparation step rejects unmapped pixel values and conflicting
overlapping structures.

Create the staged dataset and train/evaluate/predict:

```sh
python src/prepare_segmentation_dataset.py
python src/train_segmentation.py
python src/evaluate_segmentation.py
python src/predict_segmentation.py path/to/image.png
```

Segmentation reuses `data/processed/splits.csv` when image paths, hashes, or
perceptual matches identify a shared image; unmatched exact duplicates and
likely original-size/regular variants are grouped before deterministic fallback
splitting. Perceptual matching is heuristic. Check
`data/processed_segmentation/dataset_report.json`
and `pairs.csv` for the resulting pairs and split counts. The U-Net expects
indexed four-class masks and saves its best checkpoint as
`models/unet_segmentation_best.pt`. Evaluation reports Dice and IoU separately
for Brain, CSP, and Lateral ventricles. The supplied masks are geometric
approximations; the metrics indicate agreement with those annotations, not
exact anatomical boundaries.

## Pixel scales and measurements

Inspect the actual scale CSVs and candidate image-row matches:

```sh
python src/inspect_pixel_scales.py
```

Review `data/processed/pixel_scale_inspection.json` and the original CSV
documentation, then complete `configs/pixel_scale_mapping.json`. Verify each
CSV path, delimiter, header setting, image-key column and matching mode,
horizontal/vertical scale columns, and whether values mean mm/pixel or
pixels/mm. Unknown or ambiguous rows are rejected. Produce predicted masks and
measurement/error reports with:

```sh
python src/predict_segmentation.py path/to/image.png
python src/measure_structures.py --predictions results/segmentation_predictions/predictions.json
```

Measurements are generic axis-aligned width/height and pixel-area descriptors
converted with verified horizontal and vertical scales. MAE compares those
descriptors with the staged geometric masks; no output is claimed to be BPD or
head circumference. Missing structures, scales, or image identities are
reported or skipped rather than guessed.

## Local Gradio demo

After preparing data, completing any desired scale mapping, and training the
models, launch from the project root:

```sh
python app/demo.py
```

The app binds to `127.0.0.1` without a public share link. By default it loads:

- Plane classifier: `models/plane_resnet18_best.pt`
- YOLO detector: `runs/fetal_yolo/train/weights/best.pt`
- U-Net segmentation: `models/unet_segmentation_best.pt`

Set `FETALVISION_PLANE_WEIGHTS`, `FETALVISION_YOLO_WEIGHTS`, or
`FETALVISION_SEGMENTATION_WEIGHTS` to use alternate checkpoints. Missing or
invalid checkpoints are shown as unavailable while other models continue to
work. Millimeter estimates additionally require `data/processed/file_index.csv`,
a verified `configs/pixel_scale_mapping.json`, and an uploaded image that
exactly matches an indexed image file. Otherwise the app reports that
measurement is unavailable.

The demo shows checkpoint readiness at startup. YOLO detection confidence can
be adjusted in the interface; a zero-detection result means no boxes exceeded
the selected threshold. The segmentation overlay includes a color key and
per-class pixel counts, so a structure predicted as zero pixels is clearly
identified. Scale matching requires an exact image-file match and one unique
CSV row; arbitrary images and ambiguous CSV matches remain unavailable.

## Main project paths

```text
data/raw/                    Original ZIPs and dataset Readme
data/processed/              Shared extracted files, file index, and plane splits
data/processed_yolo/          Generated YOLO images, labels, and dataset YAML
data/processed_segmentation/ Generated paired images, masks, and pair manifest
configs/                     YOLO and explicit annotation/scale mapping settings
models/                      Saved plane and segmentation checkpoints
runs/fetal_yolo/             YOLO training weights
results/                     Evaluation and prediction reports
```
