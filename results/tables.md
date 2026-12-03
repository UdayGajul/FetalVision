### Split

| split | TT | TC | TV | Diverse | total |
|---|---|---|---|---|---|
| train | 1118 | 489 | 417 | 713 | 2737 |
| val | 223 | 98 | 83 | 143 | 547 |
| test | 224 | 97 | 84 | 143 | 548 |

Patients: 1844; patients in more than one split: 0; near-duplicate pairs across patients (merged into one group): 13; near-duplicate pairs crossing splits: 0.

### Plane classification (test)

| model | accuracy | macro precision | macro recall | macro F1 | n |
|---|---|---|---|---|---|
| plane_cls | 86.9% | 0.856 | 0.868 | 0.861 | 405 |
| multitask | 86.9% | 0.853 | 0.877 | 0.864 | 405 |

Per-class (plane_cls):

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

Per-class (multitask):

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| Trans-thalamic | 0.910 | 0.853 | 0.880 | 224 |
| Trans-cerebellum | 0.845 | 0.897 | 0.870 | 97 |
| Trans-ventricular | 0.804 | 0.881 | 0.841 | 84 |

| true \ pred | TT | TC | TV |
|---|---|---|---|
| TT | 191 | 16 | 17 |
| TC | 9 | 87 | 1 |
| TV | 10 | 0 | 74 |

### Calibration and uncertainty (test)

| model | T | ECE raw | ECE temp-scaled | ECE TS+MC-dropout | NLL raw | NLL TS | AUROC error (entropy) | AUROC error (MI) |
|---|---|---|---|---|---|---|---|---|
| plane_cls | 1.10 | 0.046 | 0.053 | 0.054 | 0.316 | 0.323 | 0.866 | 0.856 |
| multitask | 1.20 | 0.027 | 0.039 | 0.039 | 0.355 | 0.361 | 0.800 | 0.773 |

| model | review threshold | flagged (test) | acc. accepted | acc. flagged | errors caught |
|---|---|---|---|---|---|
| plane_cls | 0.768 | 19.5% | 94.2% | 57.0% | 64.2% |
| multitask | 0.778 | 24.2% | 94.1% | 65.3% | 65.4% |

### Segmentation (test, per-image Dice / IoU)

| model | Brain | CSP | LV | mean | global Dice Brain | global Dice CSP | global Dice LV |
|---|---|---|---|---|---|---|---|
| seg_unet | 0.963 / 0.936 | 0.606 / 0.521 | 0.560 / 0.468 | 0.710 / 0.642 | 0.969 | 0.738 | 0.690 |
| multitask | 0.963 / 0.935 | 0.624 / 0.539 | 0.578 / 0.484 | 0.722 / 0.652 | 0.968 | 0.743 | 0.703 |

| structure | presence accuracy (multi-task head) | presence F1 |
|---|---|---|
| Brain | 99.3% | 0.996 |
| CSP | 84.1% | 0.844 |
| LV | 87.0% | 0.845 |

### Biometry (test)

| measurement | MAE | median AE | bias | MAPE | Pearson r | n | MAE TT | MAE TC | MAE TV |
|---|---|---|---|---|---|---|---|---|---|
| head_ellipse_circumference_mm (HC-equivalent) | 3.60 | 2.56 | 0.06 | 1.5% | 0.997 | 401 | 3.29 | 2.98 | 5.19 |
| head_ellipse_long_axis_mm | 1.89 | 1.40 | -0.08 | 2.2% | 0.993 | 401 | 1.85 | 1.70 | 2.21 |
| head_ellipse_short_axis_mm (BPD-like, outer-outer) | 0.99 | 0.78 | 0.14 | 1.5% | 0.998 | 401 | 0.96 | 0.79 | 1.32 |
| head_ellipse_circumference_px (Diverse, no pixel size) | 20.79 | 15.48 | 8.83 | 1.5% | 0.993 | 143 | – | – | – |
| CSP_box_length_mm | 1.90 | 1.52 | 0.77 | 21.2% | 0.599 | 170 | – | – | – |
| CSP_box_width_mm | 1.10 | 0.95 | 0.88 | 24.3% | 0.738 | 170 | – | – | – |
| LV_box_length_mm | 2.02 | 1.39 | 0.35 | 19.7% | 0.476 | 115 | – | – | – |
| LV_box_width_mm | 1.09 | 0.94 | 0.63 | 21.2% | 0.518 | 115 | – | – | – |

### Consistency check and quality score (test, labelled planes)

| consistency status | n | plane accuracy |
|---|---|---|
| consistent | 397 | 87.4% |
| check | 8 | 62.5% |
| contradiction | 0 | – |

| quality band | n | plane accuracy |
|---|---|---|
| 0-49 | 3 | 33.3% |
| 50-64 | 51 | 76.5% |
| 65-79 | 154 | 79.2% |
| 80-100 | 197 | 96.4% |

Quality score AUROC for detecting a misclassification: 0.748; mean quality correct 80.5 vs incorrect 70.9; Spearman with head Dice -0.046.

Combined flag (uncertain OR not consistent): flags 21.2%, accuracy unflagged 94.7%, flagged 58.1%, catches 67.9% of errors.

### Single-task vs multi-task (test)

| setup | plane acc | macro F1 | Dice Brain | Dice CSP | Dice LV | mean Dice | mean IoU | params (M) | latency MPS bs1 (ms) | latency CPU bs1 (ms) | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| single-task (classifier + U-Net) | 86.9% | 0.861 | 0.963 | 0.606 | 0.560 | 0.710 | 0.642 | 25.51 | 71.7 | 53.0 | 0.054 |
| multi-task (shared encoder) | 86.9% | 0.864 | 0.963 | 0.624 | 0.578 | 0.722 | 0.652 | 14.33 | 69.1 | 35.3 | 0.039 |

### Efficiency (Apple M5, batch 1)

| model | params (M) | size (MB) | PyTorch CPU | PyTorch MPS fp32 | PyTorch MPS fp16 | MPS bs32 img/s | Core ML all (ANE) | Core ML GPU | Core ML CPU | Core ML vs torch argmax agree | ONNX |
|---|---|---|---|---|---|---|---|---|---|---|---|
| plane_cls | 11.18 | 44.8 | 11.7 | 25.6 | 20.5 | 153 | 0.71 | 6.7 | 8.4 | 100.00% | passed |
| seg_unet | 14.33 | 57.4 | 44.1 | 38.8 | 42.9 | 68 | 1.51 | 23.6 | 22.8 | 99.99% | passed |
| multitask | 14.33 | 57.4 | 55.2 | 38.9 | 34.1 | 62 | 1.56 | 18.7 | 22.2 | 99.99% | passed |

### Vision-language (test subset: 80 QA per type, 100 reports)

| metric | cv_pipeline_template |
|---|---|
| csp_marked | 82.5% |
| head_circumference | 71.2% |
| head_size_in_frame | 95.0% |
| location | 90.0% |
| lv_marked | 92.5% |
| plane | 81.2% |
| structures | 77.5% |
| **QA overall** | 84.3% |
| report BLEU | 85.9 |
| report ROUGE-1 F | 0.916 |
| report ROUGE-L F | 0.893 |
