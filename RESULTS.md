# FetalVision: results

Every number below comes from `results/*.json`, written by the scripts in `src/`. The tables are copied from
`results/tables.md`, which `src/make_results_tables.py` renders from those JSONs. Unless a row says otherwise,
all numbers are on the **held-out test split**.

The test split has 548 images:

- 405 plane images (TT 224, TC 97, TV 84). These have a plane label, CVAT shapes and a CSV pixel size.
- 143 "Diverse" images (HC18). These have shapes but no plane label and no pixel size.

Each model was trained **once** (seed 2026). With n = 405, one test image is worth 0.25 percentage points, and the
95% binomial confidence interval on an accuracy near 87% is about ±3.3 points. Differences smaller than that are not
evidence that one model is better.

Hardware: Apple M5 MacBook Air (16 GB), PyTorch 2.15 on MPS. The VLM runs on a Colab T4; see the
[VLM section](#7-vision-language-model-part-3).

---

## 0. Data and split

![dataset](results/figures/dataset_overview.png)

| split | TT | TC | TV | Diverse | total |
|---|---|---|---|---|---|
| train | 1118 | 489 | 417 | 713 | 2737 |
| val | 223 | 98 | 83 | 143 | 547 |
| test | 224 | 97 | 84 | 143 | 548 |

- **Leakage check:** 1844 patient groups (1038 plane-image patients + 806 HC18 subjects); 0 in more than one split. 13 near-duplicate pairs across patients were found by
  perceptual hash and merged into one group, so 0 pairs cross splits (`data/fv/split_report.json`).
  - The split is StratifiedGroupKFold, grouped by patient and stratified by plane.
  - The previous version of the project used a random image-level split. Its 82.1% accuracy is **not comparable**
    with the numbers below.
- **Mask source:** masks are rendered from the exact CVAT shapes (brain ellipse, rotated CSP/LV rectangles). Against
  the dataset's own mask export, the median IoU is Brain 0.996, CSP 0.955, LV 0.961 (`data/fv/mask_validation.json`).

## 1. Plane classification (Part 1)

ResNet-18, ImageNet init, 320×224 input, 30 epochs, class-weighted cross-entropy with label smoothing 0.05.

| model | accuracy | macro precision | macro recall | macro F1 | n |
|---|---|---|---|---|---|
| plane_cls (single-task) | 86.9% | 0.856 | 0.868 | 0.861 | 405 |
| multitask (shared encoder) | 86.9% | 0.853 | 0.877 | 0.864 | 405 |

Per class, plane_cls:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| Trans-thalamic | 0.898 | 0.866 | 0.882 | 224 |
| Trans-cerebellum | 0.841 | 0.928 | 0.882 | 97 |
| Trans-ventricular | 0.829 | 0.810 | 0.819 | 84 |

| true \ pred | TT | TC | TV |
|---|---|---|---|
| TT | 194 | 16 | 14 |
| TC | 7 | 90 | 0 |
| TV | 15 | 1 | 68 |

![cm](results/figures/confusion_matrix_plane_cls.png)

Most errors involve **TT**. TT↔TV (29 errors) are neighbouring axial planes a few millimetres apart, and both show
the CSP and the ventricles. TC and TV are almost never confused (1 error).

![training](results/figures/training_curves.png)

## 2. Structure detection: YOLO11n (Part 1)

Classes Brain / CSP / LV. Boxes are the axis-aligned bounds of the CVAT shapes. YOLO11n, 2.6M parameters,
40 epochs, imgsz 640.

| split | class | precision | recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| val | all | 0.868 | 0.854 | 0.889 | 0.584 |
| test | **all** | **0.857** | **0.879** | **0.896** | **0.588** |
| test | Brain | 0.993 | 1.000 | 1.000 | 0.956 |
| test | CSP | 0.833 | 0.874 | 0.892 | 0.452 |
| test | LV | 0.745 | 0.764 | 0.796 | 0.357 |

![yolo](results/figures/yolo_test_predictions.jpg)

LV is the hardest class: it is small, its boundary is ambiguous, and it is often only partly visible.
The low mAP@0.5:0.95 for CSP/LV reflects how loosely their box annotations are defined.

## 3. Segmentation: U-Net (Part 1)

ResNet-18 encoder with a U-Net decoder, CE + Dice loss. Classes: Background / Brain / CSP / LV.

| model | Brain Dice / IoU | CSP | LV | mean (foreground) | global Dice Brain | global Dice CSP | global Dice LV |
|---|---|---|---|---|---|---|---|
| seg_unet | 0.963 / 0.936 | 0.606 / 0.521 | 0.560 / 0.468 | 0.710 / 0.642 | 0.969 | 0.738 | 0.690 |
| multitask | 0.963 / 0.935 | 0.624 / 0.539 | 0.578 / 0.484 | 0.722 / 0.652 | 0.968 | 0.743 | 0.703 |

How the per-image numbers are computed:

- Dice is averaged over the images where the structure is annotated or predicted.
- An image where the structure is missing and the model predicts it anyway scores 0.
- "Global Dice" pools all pixels of the test set.

![seg](results/figures/segmentation_examples.png)

The presence head of the multi-task model:

| structure | accuracy | F1 |
|---|---|---|
| Brain | 99.3% | 0.996 |
| CSP | 84.1% | 0.844 |
| LV | 87.0% | 0.845 |

## 4. Biometry (Part 1 + 4)

The method:

1. Fit an ellipse (`cv2.fitEllipse`) to the largest connected component of the predicted Brain mask, at the
   original image size.
2. Compute its perimeter with Ramanujan's approximation.
3. Multiply by the CSV pixel spacing.
4. Compare with the same quantities computed from the annotated CVAT ellipse.

The paper says the brain ellipse includes the skull, so the measurement is called **HC-equivalent**. The short axis
is **BPD-like (outer-outer)**, not a clinical caliper BPD. CSP/LV sizes are the sides of the minimum-area rectangle
around the predicted region.

| measurement | MAE | median AE | bias | MAPE | Pearson r | n | MAE TT | MAE TC | MAE TV |
|---|---|---|---|---|---|---|---|---|---|
| **Head circumference, HC-equivalent (mm)** | **3.60** | 2.56 | 0.06 | 1.5% | 0.997 | 401 | 3.29 | 2.98 | 5.19 |
| Head long axis (mm) | 1.89 | 1.40 | -0.08 | 2.2% | 0.993 | 401 | 1.85 | 1.70 | 2.21 |
| Head short axis, BPD-like (mm) | 0.99 | 0.78 | 0.14 | 1.5% | 0.998 | 401 | 0.96 | 0.79 | 1.32 |
| Head circumference, Diverse (px, no spacing) | 20.79 | 15.48 | 8.83 | 1.5% | 0.993 | 143 | – | – | – |
| CSP length (mm) | 1.90 | 1.52 | 0.77 | 21.2% | 0.599 | 170 | – | – | – |
| CSP width (mm) | 1.10 | 0.95 | 0.88 | 24.3% | 0.738 | 170 | – | – | – |
| LV length (mm) | 2.02 | 1.39 | 0.35 | 19.7% | 0.476 | 115 | – | – | – |
| LV width (mm) | 1.09 | 0.94 | 0.63 | 21.2% | 0.518 | 115 | – | – | – |

The 95% Bland–Altman limits of agreement for HC are about ±9.6 mm. That figure is computed from the per-image
errors in `results/test_predictions.csv`, and the plot shows it.
4 of the 405 plane images had no usable head mask, so n = 401.

![hc](results/figures/biometry_head_circumference.png)

The head measurements are accurate (1.5% error). The CSP/LV sizes are much less accurate (about 20% error,
r 0.48–0.74): the structures are only a few millimetres across, so a few pixels of boundary disagreement is a large
relative error.

## 5. Uncertainty, calibration, consistency and quality (Part 4)

### Calibration (15-bin ECE)

| model | T | ECE raw | ECE temp-scaled | ECE TS + MC-dropout | NLL raw | NLL TS | AUROC error (entropy) | AUROC error (MI) |
|---|---|---|---|---|---|---|---|---|
| plane_cls | 1.10 | 0.046 | 0.053 | 0.054 | 0.316 | 0.323 | 0.866 | 0.856 |
| multitask | 1.20 | 0.027 | 0.039 | 0.039 | 0.355 | 0.361 | 0.800 | 0.773 |

![rel](results/figures/reliability_diagram.png)

**Temperature scaling did not help on test.** T was fitted on validation. On test it made ECE slightly worse
(0.046→0.053 and 0.027→0.039). With label smoothing the models were already close to calibrated, and with
405 test images an ECE difference of about 0.01 is within noise. The demo still uses T, because that is the
rule we fixed in advance.

### Uncertainty flag ("needs expert review")

The threshold is the 25th percentile of the MC-dropout confidence on **validation**, a fixed 25% review budget.
It is then applied unchanged to test.

| model | threshold | flagged (test) | accuracy accepted | accuracy flagged | errors caught |
|---|---|---|---|---|---|
| plane_cls | 0.768 | 19.5% | **94.2%** | 57.0% | 64.2% |
| multitask | 0.778 | 24.2% | 94.1% | 65.3% | 65.4% |

Flagging one image in five raises accuracy on the accepted images from 86.9% to 94.2% and catches about two thirds
of all errors.

![rc](results/figures/risk_coverage.png)

### Anatomical consistency check and plane-quality score

| consistency status | n | plane accuracy |
|---|---|---|
| consistent | 397 | 87.4% |
| check | 8 | 62.5% |
| contradiction | 0 | – |

| quality band | n | plane accuracy |
|---|---|---|
| 0–49 | 3 | 33.3% |
| 50–64 | 51 | 76.5% |
| 65–79 | 154 | 79.2% |
| 80–100 | 197 | **96.4%** |

- **Quality score as an error detector:** AUROC 0.748. The mean score is 80.5 for correct predictions and 70.9 for
  incorrect ones.
- **Quality score vs segmentation:** Spearman with head Dice is **−0.046**. The score says nothing about how good the
  segmentation is.
- **Combined flag (uncertain OR not consistent):** flags 21.2%; accuracy 94.7% unflagged and 58.1% flagged; catches
  67.9% of errors.

![q](results/figures/quality_vs_accuracy.png)

![gc](results/figures/gradcam_examples.png)

Grad-CAM (last ResNet stage) mostly highlights the head interior. That is a sanity check, not proof that the model
uses the anatomically correct cues.

## 6. Single-task vs multi-task (Part 2)

| setup | plane acc | macro F1 | Dice Brain | Dice CSP | Dice LV | mean Dice | mean IoU | params (M) | latency MPS bs1 (ms) | latency CPU bs1 (ms) | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| single-task (classifier + U-Net) | 86.9% | 0.861 | 0.963 | 0.606 | 0.560 | 0.710 | 0.642 | 25.51 | 13.7 | 36.8 | 0.054 |
| multi-task (shared encoder) | 86.9% | 0.864 | 0.963 | 0.624 | 0.578 | 0.722 | 0.652 | **14.33** | **8.5** | **27.8** | **0.039** |

![mt](results/figures/single_vs_multitask.png)

Compared with the two single-task models, the multi-task model:

- has the **same plane accuracy**;
- is slightly better on CSP and LV Dice (+0.018 each; one run, so treat as "at least as good");
- has **44% fewer parameters**;
- is **38% faster on the Mac GPU** and 24% faster on CPU, because one encoder pass replaces two;
- is better calibrated (ECE 0.039 vs 0.054).

Latencies were measured with the GPU otherwise idle: batch 1, 320×224, mean of repeated runs after warm-up.

## 7. Vision-language model (Part 3)

`src/make_text_dataset.py` builds the text data from the labels only. Every sentence is a fact the annotations
prove, and a regex rejects diagnostic words.

| | train | val | test |
|---|---|---|---|
| QA + report samples | 22815 | 4523 | 4577 |

Question types: plane, structures, CSP marked, LV marked, location, head size in frame, head circumference, and the
full report. The splits are identical to the vision splits.

Fine-tuning setup:

- Model: Qwen3-VL-2B-Instruct with QLoRA.
- Quantisation: 4-bit NF4 with fp16 compute.
- LoRA: r 16, α 32, on all language-model projections; 17.4M trainable parameters.
- Runs on a Colab T4; see [COLAB_GUIDE.md](COLAB_GUIDE.md).
- Local checks before shipping, both passed:
  - The collator and generation were tested on the Mac (`src/vlm/smoke_test_vlm.py`). The zero-shot base model
    describes the images but invents findings, which is why fine-tuning is needed.
  - Checkpoint resume was tested (`src/vlm/test_trainer_resume.py`).

**Colab run (Tesla T4, done):**

- 6,000 training samples (balanced over question types, fixed seed), 1 epoch, 750 optimizer steps
  (batch 4 × grad-accumulation 2). Training took 46.5 min; the 110-min budget was not hit.
- Training loss fell from 2.56 (step 10) to about 0.19 by step 100 and then stayed flat (0.15–0.21) until
  step 750. Curve: `results/figures/vlm_training_loss.png`.
- Test evaluation: 80 questions per type (560) + 100 reports, the same subset and scoring code as the pipeline
  baseline. It took 33.6 min.
- The zero-shot column was scored on a smaller subset (10 questions per type, 5 reports), so it is only indicative.

| metric | Qwen3-VL-2B zero-shot | Qwen3-VL-2B + QLoRA (ours) | CV pipeline + template |
|---|---|---|---|
| plane | 0.0% | 60.0% | 81.2% |
| structures | 30.0% | 46.2% | 77.5% |
| CSP marked | 30.0% | 52.5% | 82.5% |
| LV marked | 70.0% | 62.5% | 92.5% |
| location | 0.0% | 83.8% | 90.0% |
| head size in frame | 0.0% | 70.0% | 95.0% |
| head circumference (±5% counted correct) | 0.0% | 20.0% | 71.2% |
| head circumference mean abs. error | 201.3 mm | 21.3 mm | 3.0 mm |
| **QA overall (exact match)** | 18.6% | **56.4%** | **84.3%** |
| report BLEU | 1.7 | 73.8 | 85.9 |
| report ROUGE-1 F | 0.147 | 0.853 | 0.916 |
| report ROUGE-L F | 0.127 | 0.826 | 0.893 |

Figure: `results/figures/vlm_qa_by_type.png`. Raw files: `results/vlm_metrics.json`,
`results/vlm_test_predictions.json`, `results/sample_outputs.md`.

**What this shows:**

- Fine-tuning works as format learning. The model went from 18.6% to 56.4% QA and from BLEU 1.7 to 73.8. It now
  writes reports in the exact label-only template and uses no diagnostic language.
- **The fine-tuned VLM is clearly worse than the CV pipeline + template** (56.4% vs 84.3% QA). Most of its
  answers are the majority answer, not something read from the image:
  - plane: it answered "Trans-thalamic" to 76 of the 80 questions (all TC and TV images wrong);
  - CSP marked / LV marked: it answered "no" to all 160 questions;
  - head size in frame: it answered "medium" to all 80 questions;
  - head circumference: answers are rounded to 10 mm, with 21.3 mm mean error against 3.0 mm for the U-Net.
- **Its reports look like facts but are not.** They copy the label wording ("dataset label", "dataset CSV"),
  so a wrong plane or an invented pixel spacing reads like ground truth. Example (checked on the Mac): for the TC
  image Patient01111_Plane3_2_of_3 it wrote "Plane: Trans-thalamic (dataset label)".
- Likely reasons: a 2B model, 4-bit quantisation, one epoch over 6,000 samples, a small image size, and a loss that
  plateaued at step 100, which suggests the model learned the text templates quickly and the image-dependent parts
  little. More epochs, a higher image resolution, or class-balanced plane questions might help; none was tried.
- **Decision:** the template report driven by the CV pipeline stays the default. In the demo the VLM is an
  opt-in checkbox (off by default). Its text is labelled as the VLM's, and the pipeline measurements are printed
  under it. Locally (M5, bf16 on MPS) the adapter loads in about 11 s and writes one report in about 11 s.

On the full test set, the template reports score BLEU 87.1 and ROUGE-L 0.902.

## 8. Self-supervised pretraining and label efficiency (Part 4)

SimCLR (NT-Xent, ultrasound-specific augmentations, 160×224) was trained on 2826 unlabelled training-split images:
train plane images, train Diverse images and the extra original-size copies.

- From random init: 60 epochs.
- From ImageNet weights: 30 epochs ("ImageNet + SimCLR").

The plane classifier was then fine-tuned on 10/25/50/100% of the labelled training images. Subsets are
patient-grouped and stratified, and every initialisation uses the same subset.

| initialisation | 10% (205 imgs) | 25% (508 imgs) | 50% (1013 imgs) | 100% (2024 imgs) |
|---|---|---|---|---|
| scratch | 56.8% / 0.527 | 59.8% / 0.590 | 62.7% / 0.620 | 67.2% / 0.674 |
| SimCLR (ours, from scratch) | 67.4% / 0.649 | 71.1% / 0.705 | 76.0% / 0.741 | 81.7% / 0.801 |
| ImageNet | 78.5% / 0.756 | 84.4% / 0.830 | 85.4% / 0.847 | 88.1% / 0.875 |
| ImageNet + SimCLR | **80.0% / 0.774** | **84.7% / 0.835** | **87.4% / 0.868** | 87.9% / 0.874 |

Cells are test accuracy / macro-F1.

![le](results/figures/label_efficiency.png)

The kNN probe (frozen features, validation plane accuracy) rose from 56.9% at epoch 0 to 66.3% at epoch 50, then
64.1% at epoch 60 for the from-scratch model. The ImageNet + SimCLR model reached 72.0% at epoch 30.

![knn](results/figures/ssl_knn_probe.png)

What this shows:

- SimCLR on about 2.8k ultrasound images is a **big improvement over random init** (+10.6 to +14.5 points).
- It is **far below ImageNet pretraining**. The unlabelled set is small, and ImageNet features transfer well to
  ultrasound edges and texture.
- Continuing SimCLR from ImageNet weights gives **+1.5 / +0.3 / +2.0 / −0.2 points**. Every one of these is within
  single-run noise (±3 points), so we **do not claim** that SSL improves on ImageNet here.
- The label-efficiency runs used 15–45 epochs depending on the fraction. The 100% ImageNet run (15 epochs, 88.1%)
  therefore differs from the main `plane_cls` (30 epochs, 86.9%) by 1.2 points, which again shows the run-to-run
  noise.

## 9. Robustness (Part 4)

Each corruption is applied to the test images at six severity levels. The full table is in `results/tables.md`;
extracts:

| corruption, worst level | acc single | acc multi | Dice single | Dice multi |
|---|---|---|---|---|
| clean | 86.9% | 86.9% | 0.710 | 0.722 |
| speckle σ 0.6 | 86.9% | 87.9% | 0.711 | 0.715 |
| JPEG quality 8 | 87.9% | 87.2% | 0.699 | 0.721 |
| Gaussian blur σ 8 px | 85.2% | 82.0% | **0.486** | **0.578** |
| brightness ×0.2 | 77.8% | 80.2% | 0.683 | 0.682 |
| contrast ×0.2 | **67.9%** | **81.0%** | 0.685 | 0.651 |
| gamma 3.0 | 84.4% | 84.7% | 0.619 | 0.616 |

![rob](results/figures/robustness_curves.png)

Both models are unaffected by speckle noise, which was part of the training augmentation, and by JPEG compression,
which was not. They are sensitive to very low contrast and brightness (×0.2, far beyond the ±25% contrast and ±10%
brightness used in training) and to heavy blur, which was not trained. Segmentation degrades with blur before classification does.
The multi-task model is clearly more robust at contrast ×0.2 (+13 points) and blur σ 8 (+0.09 Dice). It is slightly
worse at blur σ 8 for classification.

## 10. Efficiency and deployment (Part 4)

Apple M5, batch 1, 320×224. All latencies are in ms.

| model | params (M) | size (MB) | PyTorch CPU | PyTorch MPS fp32 | PyTorch MPS fp16 | MPS bs32 img/s | Core ML all (ANE) | Core ML GPU | Core ML CPU | Core ML vs torch argmax | ONNX checker |
|---|---|---|---|---|---|---|---|---|---|---|---|
| plane_cls | 11.18 | 44.8 | 8.9 | 5.0 | 4.5 | 439 | **0.61** | 2.6 | 6.5 | 100.00% | passed |
| seg_unet | 14.33 | 57.4 | 28.6 | 8.3 | 7.4 | 197 | **1.08** | 4.5 | 13.7 | 99.99% | passed |
| multitask | 14.33 | 57.4 | 27.5 | 8.4 | 7.4 | 196 | **1.10** | 4.9 | 13.8 | 100.00% | passed |

- **ONNX:** exported at opset 17 and passed `onnx.checker`. onnxruntime has no wheel for Python 3.15, so the ONNX
  outputs were **not executed**.
- **Core ML:** the `.mlmodel` files (neuralnetwork backend) were run natively by `src/coreml_bench.swift`. Their
  outputs agree with PyTorch on 100% of test images for the classifier and on 99.99% of pixels for the segmentation
  argmax. The mlprogram backend is unavailable on Python 3.15.
- The YOLO detector reports 1.0 ms inference per image on MPS (ultralytics timer, plus NMS).

## 11. Demo

`python3 app/demo.py` serves <http://127.0.0.1:7860>.

**Tested** through the Gradio API on all 7 bundled test-set examples: single-task on all seven, multi-task on two,
VLM checkbox on one. The template fallback worked because there is no adapter yet. Each request took 0.3–1.0 s
(the first includes warm-up), and every request returned a PDF (1.2–1.8 MB).

On the bundled examples:

- 4 of the 6 labelled examples are classified correctly, all with confidence of 93.6% or higher.
- 2 are wrong:
  - Patient00743 (TT) is predicted as TV. The single-task model is 84.7% confident and does not flag it; the
    multi-task model also predicts TV but is 72.9% confident and **flags it for review**.
  - Patient01020 (TT) is predicted as TC with 79.6% confidence, just above the 0.768 threshold, so it is not flagged.
- The seventh example is a Diverse image with no plane label.
- These errors show the TT confusion from section 1. The examples are a random draw from the test split, not chosen
  to look good.
- For Patient01111, the measured HC-equivalent is 260.0 mm against 258.9 mm ground truth.

## 12. Limitations (honest list)

1. **CSP/LV are box annotations, not contours.** The "ground truth" masks are rotated rectangles. Dice around
   0.6 against a rectangle is partly a ceiling effect of the label format, and CSP/LV sizes have about 20% error.
   Brain/HC (an ellipse annotation) is reliable.
2. **Single training run per configuration.** There are no confidence intervals from repeated seeds. Differences
   under about 3 accuracy points (single vs multi accuracy, ImageNet vs ImageNet + SimCLR) are not significant.
3. **The SSL gain is modest.** It is large over scratch but does not beat ImageNet init. The unlabelled pool
   (2.8k images) is small for contrastive learning.
4. **Temperature scaling made test ECE slightly worse.** The uncertainty flag works (94% accuracy on accepted
   images), but the calibration curve was already close to ideal without it.
5. **The consistency check rarely fires** (8 of 405 "check", 0 contradictions). Almost all images contain the
   structures that the training priors expect for the predicted plane, so the check cannot separate TT from TV
   (both show CSP and LV). That confusion is where most errors are.
6. **The quality score does not predict segmentation quality** (Spearman −0.05 with head Dice). It does predict
   plane errors (AUROC 0.75; 96.4% accuracy in the ≥80 band).
7. **Pixel spacing:**
   - It exists only for the three plane groups. The 999 Diverse/HC18 images have no CSV, so they are evaluated in
     pixels.
   - The CSV gives one isotropic value for the 959×661 images, and some originals were resized anisotropically to
     that size. This adds an unknown error to every mm value; it applies to the ground truth too.
8. **HC distribution is bimodal** (about 175 mm and about 300 mm, consistent with routine scans at about 20 and
   about 32 weeks). MAE is therefore averaged over two populations, not over a smooth range of gestational ages.
9. **External validation was attempted and abandoned.** The HC18 challenge CSV could not be mapped reliably to the
   dataset's Diverse file names; with a wrong mapping, MAE was about 28 mm. No external-test number is reported.
10. **Biometry is not clinical.** The ellipse includes the skull, so "HC-equivalent" and "BPD-like" are not
    sonographer caliper measurements and must not be read as such.
11. **The fine-tuned VLM is weak.** QA is 56.4%, against 84.3% for the CV pipeline + template. It mostly gives the
    majority answer (TT, "no", "medium"), and its reports copy label wording, so its mistakes look like facts. It is
    kept as an opt-in demo feature, and the template stays the default (section 7).
12. **Deployment checks are partial.** ONNX was not executed (no onnxruntime for Python 3.15). Core ML latency uses
    one repeated input, so caching effects may make it optimistic.
13. **Single-centre data.** All images come from one dataset release. There is no evidence of performance on other
    scanners or sites.
14. **Plane labels are partly ambiguous.** The view that defines trans-ventricular is the lateral ventricles,
    yet 14 of the 84 TV test images have no LV annotated. On those 14, accuracy is 42.9%, against 88.6% on TV images
    with LV annotated. Example: Patient00699 has four near-identical images from one session. Three are labelled TT
    and one is labelled TV (no LV or CSP annotated). All four independently trained classifiers (single-task,
    multi-task and both 100% label-efficiency models) call that TV image TT with 88–94% confidence.
    - **Ensembling does not reliably help.** Averaging those four models, or adding flip test-time augmentation,
      changed validation accuracy by at most +0.7 points (84.4% → 85.1%), within noise. The single-task model is
      therefore kept.
    - **"Not annotated" does not mean "absent".** 64 of the 417 TV training images have neither CSP nor LV
      annotated, so a structure that is found but not annotated is not necessarily a model error.
