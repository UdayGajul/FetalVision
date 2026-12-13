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
| Text report + PDF | template filled from the model outputs (the fine-tuned VLM is a separate experiment) |

Also in the project:

- a **multi-task model** (one shared encoder: plane, segmentation, structure presence) compared with the single-task models,
- **self-supervised SimCLR pretraining** on unlabelled ultrasound and a label-efficiency study (10/25/50/100 % labels),
- **calibration** (ECE, reliability diagram), **robustness curves** (speckle, blur, brightness, contrast, gamma, JPEG),
- **ONNX / Core ML export** with latency measurements.

## Results (held-out test set, patient-grouped split)

**Data split.** 3,832 labelled images, split by patient (StratifiedGroupKFold): train 2,737 / validation 547 / test 548.
No patient appears in more than one split; 13 near-duplicate pairs found by perceptual hash were grouped together.

![dataset](results/figures/dataset_overview.png)

### 1. Plane classification (ResNet-18, 405 test images)

| model | accuracy | macro precision | macro recall | macro F1 |
|---|---|---|---|---|
| single-task | 86.9% | 0.856 | 0.868 | 0.861 |
| multi-task | 86.9% | 0.853 | 0.877 | 0.864 |

| true \ pred | TT | TC | TV |
|---|---|---|---|
| TT | 194 | 16 | 14 |
| TC | 7 | 90 | 0 |
| TV | 15 | 1 | 68 |

Most errors are TT↔TV (29): neighbouring planes that both show the CSP and the ventricles.

![cm](results/figures/confusion_matrix_plane_cls.png)

### 2. Structure detection (YOLO11n, 640 px)

| class | precision | recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|
| **all** | 0.857 | 0.879 | **0.896** | 0.588 |
| Brain | 0.993 | 1.000 | 1.000 | 0.956 |
| CSP | 0.833 | 0.874 | 0.892 | 0.452 |
| LV | 0.745 | 0.764 | 0.796 | 0.357 |

![yolo](results/figures/yolo_test_predictions.jpg)

### 3. Segmentation (U-Net, ResNet-18 encoder)

| model | Dice Brain | Dice CSP | Dice LV | mean |
|---|---|---|---|---|
| single-task | 0.963 | 0.606 | 0.560 | 0.710 |
| multi-task | 0.963 | 0.624 | 0.578 | 0.722 |

CSP/LV are annotated as rectangles, which limits their Dice.

![seg](results/figures/segmentation_examples.png)

### 4. Head biometry (ellipse fit on the predicted head mask, 401 images)

| measurement | MAE | MAPE | Pearson r |
|---|---|---|---|
| Head circumference, HC-equivalent | **3.60 mm** | 1.5% | 0.997 |
| Long axis | 1.89 mm | 2.2% | 0.993 |
| Short axis (BPD-like) | 0.99 mm | 1.5% | 0.998 |

![hc](results/figures/biometry_head_circumference.png)

### 5. Uncertainty and calibration

MC-dropout (30 samples); images below the validation 25th-percentile confidence (0.768) are flagged for expert review.

| flagged | accuracy on accepted | accuracy on flagged | errors caught |
|---|---|---|---|
| 19.5% | **94.2%** | 57.0% | 64.2% |

ECE 0.046 (raw). Temperature scaling did not improve test calibration.

![rc](results/figures/risk_coverage.png)

### 6. Single-task vs multi-task

| setup | plane acc | mean Dice | params | latency (Mac GPU) |
|---|---|---|---|---|
| classifier + U-Net | 86.9% | 0.710 | 25.5 M | 13.7 ms |
| multi-task (shared encoder) | 86.9% | 0.722 | **14.3 M** | **8.5 ms** |

Same accuracy with 44% fewer parameters and 38% lower latency.

### 7. Pretraining and label efficiency (test accuracy)

| initialisation | 10% labels | 25% | 50% | 100% |
|---|---|---|---|---|
| scratch | 56.8% | 59.8% | 62.7% | 67.2% |
| SimCLR (self-supervised) | 67.4% | 71.1% | 76.0% | 81.7% |
| ImageNet | 78.5% | 84.4% | 85.4% | 88.1% |
| ImageNet + SimCLR | 80.0% | 84.7% | 87.4% | 87.9% |

ImageNet transfer learning helps most. The extra SimCLR gain is within single-run noise.

![le](results/figures/label_efficiency.png)

### 8. Robustness and vision-language model

- Unaffected by speckle noise and JPEG compression; sensitive to very low contrast (×0.2: 67.9% single-task, 81.0% multi-task) and heavy blur.
- Fine-tuned VLM (Qwen3-VL-2B + QLoRA): QA 56.4% (zero-shot 18.6%), below the CV pipeline + template (84.3%), so the demo uses the template.

### Limitations

- CSP/LV labels are rectangles, so their Dice and size errors (~20%) are limited by the label format.
- One training run per setup; differences under ~3 points are not significant.
- Pixel spacing exists only for the three plane groups; Diverse images are measured in pixels.
- No external test set.

> Research/education prototype. It describes annotated anatomy only and makes no clinical interpretation.

---

## Dataset and citation

This project uses the public dataset **Large-Scale Annotation Dataset for Fetal Head Biometry in Ultrasound Images**
by Alzubaidi et al. (2023). The data is **not included** in this repository. Download it from Zenodo:
<https://zenodo.org/records/8265464> (DOI: [10.5281/zenodo.8265464](https://doi.org/10.5281/zenodo.8265464)).

The dataset is shared under the [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
licence. This project changed the data as follows: grayscale conversion, masks drawn from the CVAT annotations,
YOLO boxes, resizing, and a patient-grouped train/validation/test split. The images in `app/examples/` come
from this dataset.

If you use the data, please cite both:

> M. Alzubaidi, M. Agus, M. Makhlouf, F. Anver, K. Alyafei and M. Househ, "Large-scale annotation dataset for fetal
> head biometry in ultrasound images," *Data in Brief*, vol. 51, 109708, 2023.
> doi: [10.1016/j.dib.2023.109708](https://doi.org/10.1016/j.dib.2023.109708)

> M. Alzubaidi, M. Agus, M. Makhlouf, F. Anver, K. Alyafei and M. Househ, "Large-Scale Annotation Dataset for Fetal
> Head Biometry in Ultrasound Images" [Data set], Zenodo, 2023.
> doi: [10.5281/zenodo.8265464](https://doi.org/10.5281/zenodo.8265464)

```bibtex
@article{alzubaidi2023fetalhead,
  author  = {Alzubaidi, Mahmood and Agus, Marco and Makhlouf, Michel and Anver, Fatima and Alyafei, Khalid and Househ, Mowafa},
  title   = {Large-scale annotation dataset for fetal head biometry in ultrasound images},
  journal = {Data in Brief},
  volume  = {51},
  pages   = {109708},
  year    = {2023},
  doi     = {10.1016/j.dib.2023.109708}
}

@dataset{alzubaidi2023zenodo,
  author    = {Alzubaidi, Mahmood and Agus, Marco and Makhlouf, Michel and Anver, Fatima and Alyafei, Khalid and Househ, Mowafa},
  title     = {Large-Scale Annotation Dataset for Fetal Head Biometry in Ultrasound Images},
  publisher = {Zenodo},
  year      = {2023},
  doi       = {10.5281/zenodo.8265464},
  url       = {https://zenodo.org/records/8265464}
}
```

## Trained models

The trained checkpoints (`models/*.pt`, 43–55 MB each) are not in this repository. Run the commands in section 2
to train them again; `models/` holds the training histories.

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

# Part 3: VLM dataset + Colab package (GPU part runs on Colab, see VLM on Colab below)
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

A checkbox switches the demo to the multi-task model. The text report always comes from the template. The
fine-tuned VLM was evaluated (Results section 8) but is not part of the demo, because it is less accurate than the
template; `app/vlm_local.py` can still load the adapter for experiments.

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
models/                    training histories (*.history.json); the .pt checkpoints are not in the repository
results/                   metrics JSON + results/figures/*.png
data/                      README.md: where to download the dataset (data itself not included)
test_set/                  copies of the 548 test images + ground_truth.csv (not in git)
```

## VLM on Colab

The VLM part needs an NVIDIA GPU (Colab T4, about 2–2.5 h):

1. Run `python3 src/make_text_dataset.py` and `python3 src/make_colab_package.py`.
2. Upload `colab_package.zip` to `My Drive/FetalVision/`.
3. Open `notebooks/colab_vlm_finetune.ipynb` in Colab, choose a T4 GPU, and run all cells.
4. Unzip the downloaded adapter into `models/vlm_adapter/`, then run `python3 src/vlm/import_colab_results.py`.
