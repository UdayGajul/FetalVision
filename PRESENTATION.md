# FetalVision: 10-minute presentation outline

Every number is from [RESULTS.md](RESULTS.md). The figures are in `results/figures/`.
The timings add up to about 10 minutes; the live demo takes about 2 of them.

---

## Slide 1: Title and problem (0:40)

- **FetalVision:** analysis of a single fetal head ultrasound image.
- The problem: during a routine scan the sonographer must:
  1. find a *standard plane* (trans-thalamic, trans-cerebellar or trans-ventricular),
  2. check that the right structures are visible,
  3. measure the head.

  This is operator-dependent and slow to learn.
- Our goal: one tool that does all three, **says when it is unsure**, and explains itself.

## Slide 2: Dataset (0:50) — `dataset_overview.png`

- Alzubaidi et al., *Data in Brief* 2023 (Zenodo 8265464): 3,832 images in total.
  - 2,833 plane images (TT/TC/TV) from 1,038 patients.
  - 999 extra HC18 "Diverse" images.
- Annotations: a CVAT ellipse for the brain (skull included) and rotated boxes for CSP and LV. A CSV gives the
  pixel size.
- **Key decision: no leakage.**
  - The split is grouped by patient, with near-duplicate images merged: 0 patients and 0 near-duplicate pairs cross
    splits.
  - An earlier image-level split inflated results, so its 82% is not comparable.
- Test set: 405 labelled plane images plus 143 Diverse images.

## Slide 3: System overview (0:50)

The pipeline diagram:

```text
image → [ResNet-18 encoder]
          ├→ plane head → MC-dropout → confidence + review flag
          ├→ U-Net decoder → mask → ellipse → HC / axes in mm
          ├→ Grad-CAM
          └→ (presence head, multi-task only)
image → YOLO11n → Brain / CSP / LV boxes
all → consistency check + quality score → template or VLM report → PDF
```

## Slide 4: Part 1 results (1:20) — confusion matrix, `yolo_test_predictions.jpg`, `biometry_head_circumference.png`

| Task | Test result |
|---|---|
| Plane classification | **86.9% accuracy**, macro-F1 0.861 |
| YOLO detection | **mAP@0.5 0.896** (Brain 1.000, CSP 0.892, LV 0.796) |
| Segmentation Dice | Brain **0.963**, CSP 0.606, LV 0.560 |
| HC-equivalent | **MAE 3.60 mm (1.5%)**, r 0.997, n = 401 |

- Most errors are TT↔TV, neighbouring planes that both show the CSP and the ventricles.
- CSP/LV Dice is limited by the box-shaped labels.

## Slide 5: Part 2, multi-task vs single-task (1:00) — `single_vs_multitask.png`

- One shared encoder replaces two separate networks.
- Same accuracy (86.9%); Dice slightly higher (0.722 vs 0.710).
- **44% fewer parameters** (14.3M vs 25.5M) and **38% faster** on the Mac GPU (8.5 vs 13.7 ms).
- Better calibrated (ECE 0.039 vs 0.054) and more robust at low contrast (81.0% vs 67.9%).

## Slide 6: Trust (1:20) — `reliability_diagram.png`, `risk_coverage.png`, `quality_vs_accuracy.png`, `gradcam_examples.png`

- **Uncertainty:** MC-dropout with a review flag at a fixed 25% budget (threshold set on validation).
  - Flags 19.5% of test images.
  - Accuracy on the accepted images is **94.2%**, against 57.0% on the flagged ones.
  - Catches 64% of the errors.
- **Quality score:** images scoring ≥80 are **96.4%** accurate (n = 197).
- **Grad-CAM:** attention falls inside the skull.
- **Honest negatives:**
  - Temperature scaling did not improve ECE.
  - The consistency check rarely fires.
  - The quality score does not track segmentation Dice.

## Slide 7: Self-supervised learning and robustness (1:00) — `label_efficiency.png`, `robustness_curves.png`

- SimCLR on 2.8k unlabelled ultrasound images, compared with scratch: **+10.6 points at 10% labels, +14.5 at 100%**.
- It does not beat ImageNet init. ImageNet + SimCLR gives +1.5 points at 10% labels, which is within single-run
  noise, so we claim no improvement.
- Robustness: flat under speckle and JPEG; degrades under very low contrast and heavy blur.

## Slide 8: Vision-language report (0:50)

- A text dataset built only from labels: 22.8k train QA/report samples, with diagnostic words blocked by regex.
- Qwen3-VL-2B with QLoRA (4-bit, fp16) on a Colab T4: 17.4M trainable parameters, resumable.
- CV-pipeline baseline on the same questions: **84.3% QA exact match**, BLEU 85.9.
- Colab T4 run: 750 steps in 46.5 min. Test QA went from **18.6% (zero-shot) to 56.4%**, and BLEU from 1.7 to 73.8.
- **Honest result: still worse than the CV pipeline + template (84.3%).** It mostly gives the majority answer
  (TT for 76/80 plane questions, "no" for every CSP/LV question), so the template stays the default.
- The demo falls back to the template report when the adapter is missing.

## Slide 9: Live demo (2:00)

Run `python3 app/demo.py` and open <http://127.0.0.1:7860>.

1. Click **Patient01111_Plane3_2_of_3**. Expected: TC at 98.3% and quality 94/100. Show Grad-CAM, the boxes and the
   mask. HC is 260.0 mm against 258.9 mm ground truth. Download the PDF.
2. Click **Patient00743_Plane3_2_of_2** with *multi-task* ticked. It is predicted TV at 72.9% and **flagged for
   review**; the true plane is TT. This shows the safety net working.
3. Optional: the deployment angle. Core ML on the Neural Engine runs at 0.6 ms (classifier) and 1.1 ms (multi-task).

## Slide 10: Limitations and next steps (0:50)

- Limitations:
  - Single seed and single centre.
  - CSP/LV labels are boxes.
  - Pixel spacing is approximate (isotropic value after resizing).
  - "HC-equivalent" includes the skull, so it is not a clinical caliper measurement.
- Next:
  - Multiple seeds with confidence intervals.
  - External test (HC18, with a correct mapping).
  - Contour labels for CSP/LV.
  - A TT/TV-specific cue such as the thalami.
  - A stronger VLM: more epochs, higher resolution, class-balanced plane questions.

---

## Likely questions and answers

**Q: How do you know there is no data leakage?**
The split is grouped by patient ID, and HC18 subject numbers are used for the Diverse images. Perceptual-hash
near-duplicates were merged into one group before splitting. `split_report.json` shows 0 patients and 0
near-duplicate pairs crossing splits.

**Q: Why is CSP/LV Dice only about 0.6 when Brain is 0.96?**
CSP and LV are annotated as rotated rectangles, not outlines. The model predicts anatomical blobs and the reference
is a box, so Dice is capped. The structures are also only a few millimetres across, so a few pixels of error is a
large fraction. The brain is an ellipse annotation and reaches 0.96.

**Q: Is your HC a clinical head circumference?**
No. The annotated ellipse includes the skull (as stated in the paper), so we call it *HC-equivalent* and the short
axis *BPD-like (outer-outer)*. It agrees with the annotation to 3.6 mm MAE (1.5%).

**Q: Why use MC-dropout and not just softmax confidence?**
It gives both confidence and epistemic uncertainty (mutual information). Entropy detects errors with AUROC 0.866.
At a fixed 25% review budget, the accepted images are 94.2% accurate.

**Q: Temperature scaling made calibration worse. Is that a bug?**
No. T was fitted on validation (1.10). The model was already well calibrated thanks to label smoothing (ECE 0.046),
and on 405 test images a 0.007 change is within noise. We report it rather than hide it.

**Q: Did self-supervised learning help?**
Compared with random init, yes: +10 to +15 points. Compared with ImageNet init, not measurably. The unlabelled pool
of about 2.8k images is small for contrastive learning, while ImageNet features already transfer well.

**Q: Why is the multi-task model not more accurate?**
The tasks share low-level features and none dominates, so accuracy is equal and Dice slightly better. The real gains
are efficiency (44% fewer parameters, 38% faster), calibration and robustness at low contrast.

**Q: What does the consistency check add?**
It compares the predicted plane with the structures found, using priors from the training labels, and compares YOLO
with the U-Net. It rarely fires (8 of 405 images) because TT and TV both contain the CSP and the LV. We report it as a
weak signal, not a selling point.

**Q: Why is the fine-tuned VLM worse than your template?**
It learned the report format (BLEU 1.7 → 73.8) but not enough of the image content. With a 2B model in 4-bit, one
epoch over 6k samples and a loss that plateaued by step 100, it falls back on the most common answer. The CV models
are trained directly on each task, so their facts are more accurate. We keep the template as the default.

**Q: Could the VLM produce a diagnosis?**
The training text contains only label-derived facts, with diagnostic vocabulary blocked by regex. Even so, the
outputs of any generative model must be treated as unverified. The demo labels every report as research-only.

**Q: How fast is it, and could it run on a device?**
Measured on the M5:

| Runtime | Classifier | Multi-task |
|---|---|---|
| PyTorch MPS | 5.0 ms | 8.4 ms |
| Core ML on the Neural Engine | 0.61 ms | 1.10 ms |

Core ML outputs match PyTorch in 100% of classifier predictions. The ONNX export passes the checker but was not
executed, because onnxruntime is unavailable for Python 3.15.

**Q: What is the biggest weakness?**
The TT vs TV confusion, plus single-seed and single-centre evaluation. Two TT errors appear in the demo examples;
one of them is flagged by the multi-task model.
