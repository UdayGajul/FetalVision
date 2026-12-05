# FetalVision

Fetal head ultrasound analysis on the *Large-Scale Annotation Dataset for Fetal Head Biometry*
(Alzubaidi et al., Data in Brief 51, 2023; [Zenodo 8265464](https://zenodo.org/records/8265464)).

From one ultrasound image, FetalVision produces:

| Output | How |
|---|---|
| Standard plane (trans-thalamic / trans-cerebellar / trans-ventricular) | ResNet-18 classifier (ImageNet init), temperature-scaled |
| Confidence + "needs expert review" flag | MC-dropout (30 samples); flags images below the 25th percentile of validation confidence (fixed review budget) |
| Grad-CAM heatmap | last ResNet stage |
| Structure boxes (Brain, CSP, LV) | YOLO11n (640 px) |
| Segmentation (Background / Brain / CSP / LV) | U-Net with ResNet-18 encoder |
| Head-ellipse biometry in mm (HC-equivalent, long/short axis), CSP/LV size | ellipse fitted to the predicted head mask × CSV pixel spacing |
| Anatomical consistency check | predicted plane vs structures found (training-label priors) and YOLO vs U-Net agreement |
| Plane-quality score 0–100 | certainty, consistency, ellipse fit, head in frame, sharpness |
| Text report + PDF | template, or a QLoRA-fine-tuned Qwen3-VL-2B if its adapter is present |

Also in the project:

- a **multi-task model** (one shared encoder: plane, segmentation, structure presence) compared with the single-task models,
- **self-supervised SimCLR pretraining** on unlabelled ultrasound and a label-efficiency study (10/25/50/100 % labels),
- **calibration** (ECE, reliability diagram), **robustness curves** (speckle, blur, brightness, contrast, gamma, JPEG),
- **ONNX / Core ML export** with latency measurements.

### Headline results (held-out test set, patient-grouped split)

| Task | Result |
|---|---|
| Plane classification (405 images) | 86.9% accuracy, macro-F1 0.861 |
| Uncertainty flag (25% review budget) | 94.2% accuracy on accepted images, 19.5% flagged |
| YOLO detection | mAP@0.5 0.896, mAP@0.5:0.95 0.588 |
| Segmentation Dice (Brain / CSP / LV) | 0.963 / 0.606 / 0.560 |
| HC-equivalent | MAE 3.60 mm (1.5%), r 0.997 |
| Multi-task vs single-task | same accuracy, 44% fewer params, 38% faster |
| Fine-tuned VLM (Qwen3-VL-2B + QLoRA) | QA 56.4% (zero-shot 18.6%), BLEU 73.8; worse than the CV pipeline + template (84.3%), so it is opt-in |

All numbers are in **[RESULTS.md](RESULTS.md)**, and the talk outline is in **[PRESENTATION.md](PRESENTATION.md)**.
The Colab steps for the VLM are in **[COLAB_GUIDE.md](COLAB_GUIDE.md)**, and related work is in **[LITERATURE_SURVEY.md](LITERATURE_SURVEY.md)**.

> Research/education prototype. It describes annotated anatomy only and makes no clinical interpretation.

---

## 1. Setup (macOS, Apple silicon)

```sh
cd FetalVision
python3 -m pip install -r requirements.txt
```

The data goes in `data/raw/`: the 8 Zenodo ZIPs + `Readme.txt`. These files are only read, never modified.

## 2. Run everything from a clean start

Approximate times are for an Apple M5 MacBook Air (MPS).

```sh
# data: patient-grouped split, masks rendered from the CVAT shapes, YOLO labels, caches   (~2 min)
python3 src/prepare_data.py

# Part 1 + 2: single-task models and the multi-task model                                 (~2.5 h)
python3 src/train.py --tasks cls          --name plane_cls  --epochs 30
python3 src/train.py --tasks seg          --name seg_unet   --epochs 30
python3 src/train.py --tasks cls,seg,pres --name multitask  --epochs 30
python3 src/train_yolo.py --epochs 40                                                     # (~1.3 h)
python3 src/evaluate_yolo.py

# Part 4: self-supervised pretraining + label-efficiency study                             (~3 h)
python3 src/ssl_pretrain.py --epochs 60 --name ssl_simclr
python3 src/ssl_pretrain.py --epochs 30 --init imagenet --lr 3e-4 --name ssl_simclr_in
#   for INIT in scratch imagenet models/ssl_simclr.pt models/ssl_simclr_in.pt, FRAC/EPOCHS in 0.1/45 0.25/30 0.5/20 1.0/15:
python3 src/train.py --tasks cls --name le/le_<init>_<frac> --init <INIT> --frac <FRAC> --epochs <EPOCHS> --quiet
python3 src/label_efficiency.py

# Part 5: evaluation, calibration, biometry, consistency, quality, robustness, efficiency  (~15 min)
python3 src/evaluate_all.py
python3 src/robustness.py
python3 src/export_models.py

# Part 3: VLM dataset + Colab package (GPU part runs on Colab, see COLAB_GUIDE.md)
python3 src/make_text_dataset.py
python3 src/make_colab_package.py          # -> colab_package.zip
python3 src/vlm/build_notebook.py          # -> notebooks/colab_vlm_finetune.ipynb
python3 src/vlm/eval_pipeline_qa.py        # CV-pipeline baseline on the same VQA test set
python3 src/vlm/import_colab_results.py    # after Colab: metrics -> results/vlm_metrics.json

# demo
python3 src/make_examples.py
python3 src/export_test_set.py             # -> test_set/ (548 test images by true plane) + ground_truth.csv
python3 app/demo.py                        # http://127.0.0.1:7860
```

`work/queue.txt` + `work/runner.sh` contain the exact job queue used for this run.

## 3. Live demo

```sh
python3 app/demo.py
```

Open <http://127.0.0.1:7860> and click one of the seven test-set examples, or drag in any image from
`test_set/` (made by `python3 src/export_test_set.py`; folders are named by the true plane). The page shows:

- plane, calibrated confidence and the uncertainty flag,
- the Grad-CAM, YOLO and segmentation images,
- measurements in mm (pixel spacing comes from the dataset CSV for dataset images; you can also type it in),
- the consistency check and the quality score,
- the text report and a **PDF report download**,
- a **ground-truth check**: for a dataset image, the panel shows the annotated plane, structures and head
  measurements next to the model's output, with the error. It warns you if the image is not from the test split.

`test_set/ground_truth.csv` lists every test image with its truth and the model's evaluation output
(filter `model_correct = NO` for the 53 misclassified images).

A checkbox switches the demo to the multi-task model. If `models/vlm_adapter/` contains the LoRA adapter from
Colab, a second checkbox (off by default) writes the report with the fine-tuned VLM instead. It is less accurate
than the template report (RESULTS.md section 7), and the first use takes about 10 s to load the model.

## 4. Key design decisions

- **No leakage:** the split is grouped by patient (`PatientXXXXX` for the three planes, HC18 subject number for
  the diverse images). Every image of a patient lands in the same split: all of their planes, plus the resized and
  original-size copies. Perceptual-hash near-duplicates across patients are merged into one group before splitting.
  `data/fv/split_report.json` shows 0 patients in more than one split and 0 near-duplicate pairs crossing splits.
  The split is 70/15/15, stratified by plane (StratifiedGroupKFold).
- **Labels from the source of truth:** the CVAT XML stores the exact brain ellipse (cx, cy, rx, ry, rotation) and the
  rotated CSP/LV rectangles. Masks are rendered from these shapes. Checked against the dataset's own mask export,
  the median IoU is Brain 0.996, CSP 0.955, LV 0.961 (`data/fv/mask_validation.json`). YOLO boxes are the
  axis-aligned bounds of the same shapes, which adds the **Brain** class that the earlier version lacked.
- **Pixel spacing:** the CSV value ("Pixel in mm") applies to the 959×661 images. Applied to the annotated
  ellipses it gives head circumferences of 186–309 mm (median by group), which fits 18–40 weeks of gestation.
  The 999 "Diverse" (HC18) images have no CSV, so mm values are only available for the three plane groups.
- **Measurement names:** the paper says the brain ellipse "includes the fetal skull", so its circumference is
  reported as *HC-equivalent*. The short axis is *BPD-like (outer-outer)*, not a caliper BPD.

## 5. Project layout

```text
src/common.py              paths, constants, geometry (ellipse perimeter, mask rendering, GT biometry)
src/prepare_data.py        ZIPs -> data/fv/ (images, masks, annotations.json, split, YOLO set, caches)
src/models.py              FetalNet: ResNet encoder + plane head / U-Net decoder / presence head
src/train_lib.py           in-memory data, GPU augmentation, losses, Dice/IoU
src/train.py               trainer for single- and multi-task models (also label-efficiency runs)
src/ssl_pretrain.py        SimCLR on unlabelled ultrasound (+ kNN probe)
src/train_yolo.py, evaluate_yolo.py
src/pipeline.py            inference: MC-dropout, Grad-CAM, segmentation post-processing, biometry, consistency, quality
src/evaluate_all.py        test-set metrics + figures; writes results/pipeline_config.json for the demo
src/robustness.py, label_efficiency.py, export_models.py, report_pdf.py, make_examples.py
src/export_test_set.py     -> test_set/ + ground_truth.csv for checking results by hand
src/make_text_dataset.py   label-derived reports + QA (no diagnostic vocabulary, enforced by regex)
src/make_colab_package.py  -> colab_package.zip
src/vlm/                   vlm_utils (collator/generation/metrics), notebook builder, local tests, baseline
app/demo.py, app/vlm_local.py, app/examples/
notebooks/colab_vlm_finetune.ipynb
models/                    checkpoints (+ models/vlm_adapter/ after Colab)
results/                   metrics JSON + results/figures/*.png
test_set/                  copies of the 548 test images + ground_truth.csv (not in git)
backup/pre_rewrite_2026-12-04/   the previous version of the project (code, logs, checkpoints)
```
