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

### YOLO detection

| split | class | precision | recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| val | all | 0.868 | 0.854 | 0.889 | 0.584 |
| val | Brain | 0.997 | 1.000 | 1.000 | 0.951 |
| val | CSP | 0.854 | 0.865 | 0.899 | 0.471 |
| val | LV | 0.753 | 0.699 | 0.767 | 0.330 |
| test | all | 0.857 | 0.879 | 0.896 | 0.588 |
| test | Brain | 0.993 | 1.000 | 1.000 | 0.956 |
| test | CSP | 0.833 | 0.874 | 0.892 | 0.452 |
| test | LV | 0.745 | 0.764 | 0.796 | 0.357 |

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
| single-task (classifier + U-Net) | 86.9% | 0.861 | 0.963 | 0.606 | 0.560 | 0.710 | 0.642 | 25.51 | 13.7 | 36.8 | 0.054 |
| multi-task (shared encoder) | 86.9% | 0.864 | 0.963 | 0.624 | 0.578 | 0.722 | 0.652 | 14.33 | 8.5 | 27.8 | 0.039 |

### Label efficiency (test plane accuracy / macro-F1)

| initialisation | 10% (205 imgs) | 25% (508 imgs) | 50% (1013 imgs) | 100% (2024 imgs) |
|---|---|---|---|---|
| scratch | 56.8% / 0.527 | 59.8% / 0.590 | 62.7% / 0.620 | 67.2% / 0.674 |
| ssl | 67.4% / 0.649 | 71.1% / 0.705 | 76.0% / 0.741 | 81.7% / 0.801 |
| imagenet | 78.5% / 0.756 | 84.4% / 0.830 | 85.4% / 0.847 | 88.1% / 0.875 |
| sslin | 80.0% / 0.774 | 84.7% / 0.835 | 87.4% / 0.868 | 87.9% / 0.874 |

SimCLR kNN probe (val plane accuracy, frozen features): ep 0: 56.9%, ep 10: 55.0%, ep 20: 58.9%, ep 30: 60.1%, ep 40: 64.6%, ep 50: 66.3%, ep 60: 64.1%

### Robustness (test)

| corruption | level | acc single | acc multi | Dice single | Dice multi |
|---|---|---|---|---|---|
| speckle noise (sigma) | 0 | 86.9% | 86.9% | 0.710 | 0.722 |
| speckle noise (sigma) | 0.1 | 87.7% | 86.7% | 0.711 | 0.722 |
| speckle noise (sigma) | 0.2 | 87.9% | 86.7% | 0.711 | 0.720 |
| speckle noise (sigma) | 0.3 | 88.1% | 87.2% | 0.708 | 0.718 |
| speckle noise (sigma) | 0.45 | 86.7% | 87.4% | 0.712 | 0.716 |
| speckle noise (sigma) | 0.6 | 86.9% | 87.9% | 0.711 | 0.715 |
| gaussian blur (sigma px) | 0 | 86.9% | 86.9% | 0.710 | 0.722 |
| gaussian blur (sigma px) | 1 | 87.2% | 87.2% | 0.709 | 0.720 |
| gaussian blur (sigma px) | 2 | 87.9% | 87.4% | 0.698 | 0.724 |
| gaussian blur (sigma px) | 3.5 | 86.2% | 86.7% | 0.683 | 0.711 |
| gaussian blur (sigma px) | 5 | 84.4% | 85.9% | 0.638 | 0.670 |
| gaussian blur (sigma px) | 8 | 85.2% | 82.0% | 0.486 | 0.578 |
| brightness (gain) | 1 | 86.9% | 86.9% | 0.710 | 0.722 |
| brightness (gain) | 0.8 | 87.2% | 87.4% | 0.712 | 0.722 |
| brightness (gain) | 0.6 | 87.7% | 86.9% | 0.712 | 0.717 |
| brightness (gain) | 0.45 | 88.1% | 87.7% | 0.713 | 0.717 |
| brightness (gain) | 0.3 | 86.2% | 85.9% | 0.707 | 0.709 |
| brightness (gain) | 0.2 | 77.8% | 80.2% | 0.683 | 0.682 |
| contrast (factor) | 1 | 87.2% | 86.9% | 0.709 | 0.720 |
| contrast (factor) | 0.8 | 86.9% | 86.9% | 0.709 | 0.724 |
| contrast (factor) | 0.6 | 87.4% | 87.4% | 0.708 | 0.717 |
| contrast (factor) | 0.45 | 87.7% | 87.9% | 0.710 | 0.714 |
| contrast (factor) | 0.3 | 82.7% | 86.4% | 0.704 | 0.701 |
| contrast (factor) | 0.2 | 67.9% | 81.0% | 0.685 | 0.651 |
| gamma | 1 | 86.9% | 86.9% | 0.710 | 0.722 |
| gamma | 1.3 | 87.4% | 86.9% | 0.711 | 0.722 |
| gamma | 1.6 | 88.4% | 87.2% | 0.710 | 0.715 |
| gamma | 2.0 | 87.9% | 85.9% | 0.693 | 0.702 |
| gamma | 2.5 | 85.7% | 85.9% | 0.665 | 0.672 |
| gamma | 3.0 | 84.4% | 84.7% | 0.619 | 0.616 |
| JPEG quality | 100 | 86.9% | 87.2% | 0.709 | 0.722 |
| JPEG quality | 60 | 86.9% | 86.9% | 0.708 | 0.721 |
| JPEG quality | 40 | 87.4% | 87.2% | 0.709 | 0.723 |
| JPEG quality | 25 | 86.9% | 87.4% | 0.716 | 0.722 |
| JPEG quality | 15 | 86.4% | 85.9% | 0.710 | 0.722 |
| JPEG quality | 8 | 87.9% | 87.2% | 0.699 | 0.721 |

### Efficiency (Apple M5, batch 1)

| model | params (M) | size (MB) | PyTorch CPU | PyTorch MPS fp32 | PyTorch MPS fp16 | MPS bs32 img/s | Core ML all (ANE) | Core ML GPU | Core ML CPU | Core ML vs torch argmax agree | ONNX |
|---|---|---|---|---|---|---|---|---|---|---|---|
| plane_cls | 11.18 | 44.8 | 8.9 | 5.0 | 4.5 | 439 | 0.61 | 2.6 | 6.5 | 100.00% | passed |
| seg_unet | 14.33 | 57.4 | 28.6 | 8.3 | 7.4 | 197 | 1.08 | 4.5 | 13.7 | 99.99% | passed |
| multitask | 14.33 | 57.4 | 27.5 | 8.4 | 7.4 | 196 | 1.10 | 4.9 | 13.8 | 100.00% | passed |

### Vision-language (test subset: 80 QA per type, 100 reports)

| metric | zero_shot_base | fine_tuned | cv_pipeline_template |
|---|---|---|---|
| csp_marked | 30.0% | 52.5% | 82.5% |
| head_circumference | 0.0% | 20.0% | 71.2% |
| head_size_in_frame | 0.0% | 70.0% | 95.0% |
| location | 0.0% | 83.8% | 90.0% |
| lv_marked | 70.0% | 62.5% | 92.5% |
| plane | 0.0% | 60.0% | 81.2% |
| structures | 30.0% | 46.2% | 77.5% |
| **QA overall** | 18.6% | 56.4% | 84.3% |
| report BLEU | 1.7 | 73.8 | 85.9 |
| report ROUGE-1 F | 0.147 | 0.853 | 0.916 |
| report ROUGE-L F | 0.127 | 0.826 | 0.893 |
