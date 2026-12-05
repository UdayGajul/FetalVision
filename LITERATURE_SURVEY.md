# FetalVision: literature survey

This list contains the papers this project builds on and compares against. Each one has the full citation, what it
did, and how FetalVision relates to it. All entries were checked to exist; links point to free versions where
possible. Entries marked *preprint* are arXiv papers without a confirmed peer-reviewed version.

---

## A. Dataset and clinical background

**[1] Alzubaidi M., Agus M., Makhlouf M., Anver F., Alyafei K., Househ M.** *Large-scale annotation dataset for
fetal head biometry in ultrasound images.* Data in Brief 51, 109708 (2023).
doi:10.1016/j.dib.2023.109708. [PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10630602/) ·
[Zenodo 8265464](https://zenodo.org/records/8265464)

- **What it is:** the dataset used here. It has 3,832 images at 959×661 pixels, with brain, CSP and LV annotations,
  released under CC BY 4.0.
- **Annotation agreement:** two annotators, ICC about 0.86–0.89 and Jaccard about 0.855–0.857.
- **Sources:** it re-annotates images from [3] and [5].
- **For us:** this is the source of all labels. The paper's inter-rater agreement is a natural upper bound when
  judging our CSP/LV Dice.

**[2] Alzubaidi M., Shah U., Agus M., Househ M.** *FetSAM: Advanced segmentation techniques for fetal head
biometrics in ultrasound imagery.* IEEE Open Journal of Engineering in Medicine and Biology 5, 281–295 (2024).
[PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11100952/)

- **What it did:** the dataset authors' own segmentation model, a prompt-based model built on SAM, with the same
  four classes (background, brain, CSP, LV). It reports a mean DSC of 0.901.
- **For us:** the closest prior work, and the main baseline for segmentation.
- **Not directly comparable:** FetSAM needs a bounding-box prompt for every image and uses a different split. Our
  U-Net is fully automatic and patient-grouped, with mean foreground Dice 0.710 (Brain 0.963).

**[3] Burgos-Artizzu X.P. et al.** *Evaluation of deep convolutional neural networks for automatic classification of
common maternal fetal ultrasound planes.* Scientific Reports 10, 10200 (2020). doi:10.1038/s41598-020-67076-5.
[PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7311420/)

- **What it is:** the FETAL_PLANES_DB dataset: 12,400 images from 1,792 patients. Brain images are subdivided into
  trans-thalamic, trans-cerebellum and trans-ventricular.
- **Finding:** CNNs match humans on coarse planes, but **fine-grained brain-plane classification remains hard**.
- **For us:** this is the source of our three plane images, and it predicts exactly our main error mode (TT↔TV).

**[4] Salomon L.J. et al.** *ISUOG Practice Guidelines: ultrasound assessment of fetal biometry and growth.*
Ultrasound in Obstetrics & Gynecology 53(6), 715–723 (2019). doi:10.1002/uog.20272.
[ISUOG](https://www.isuog.org/resource/isuog-practice-guidelines-ultrasound-assessment-of-fetal-biometry-and-growth-pdf.html)

- **What it is:** the clinical standard for which plane to use for HC/BPD and how to place the ellipse (outer
  edges).
- **For us:** we call our measurement "HC-equivalent" and not clinical HC, because the dataset ellipse is not
  guaranteed to follow this protocol.

**[5] van den Heuvel T.L.A., de Bruijn D., de Korte C.L., van Ginneken B.** *Automated measurement of fetal head
circumference using 2D ultrasound images.* PLOS ONE 13(8), e0200412 (2018). doi:10.1371/journal.pone.0200412.
[PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6107118/)

- **What it is:** the HC18 challenge dataset, which is the source of our 999 "Diverse" images.
- **Method:** a classical pipeline (random forest, Hough transform, ellipse fit) that measures HC comparably to a
  sonographer.
- **For us:** our ellipse-fit step follows the same idea, applied on top of a CNN mask.

## B. Deep learning for fetal ultrasound: reviews

**[6] Fiorentino M.C., Villani F.P., Di Cosmo M., Frontoni E., Moccia S.** *A review on deep-learning algorithms
for fetal ultrasound-image analysis.* Medical Image Analysis 83, 102629 (2023). doi:10.1016/j.media.2022.102629.
[arXiv](https://arxiv.org/abs/2201.12260)

- **What it covers:** more than 140 papers, across plane detection, structure analysis and biometry. It is the best
  single overview of the field.

**[7] Alzubaidi M. et al.** *Toward deep observation: a systematic survey on artificial intelligence techniques to
monitor fetus via ultrasound images.* iScience 25(8), 104713 (2022). doi:10.1016/j.isci.2022.104713.
[PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC9287600)

- **What it is:** a PRISMA systematic review of AI for fetal growth monitoring, by the dataset authors.

## C. Standard-plane classification

**[8] Baumgartner C.F. et al.** *SonoNet: real-time detection and localisation of fetal standard scan planes in
freehand ultrasound.* IEEE Transactions on Medical Imaging 36(11), 2204–2215 (2017). doi:10.1109/TMI.2017.2712367.
[arXiv](https://arxiv.org/abs/1612.05601)

- **What it did:** the landmark CNN for 13 standard planes, with weakly supervised localisation (saliency).
- **For us:** it motivates our Grad-CAM, which plays the same "where does it look" role.

**[9] LPC-SonoNet: A lightweight network based on SonoNet and light pyramid convolution for fetal ultrasound
standard plane detection.** Sensors 24(23), 7510 (2024). doi:10.3390/s24237510.
[PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11644059/)

- **What it did:** 9-class classification on [3], with brain planes split into TT/TC/TV/other. It reports 91.9%
  accuracy with 4.3M parameters.
- **For us:** a reference point for brain-plane accuracy, though it uses a different dataset and split.

## D. Methods used in FetalVision

| # | Paper | Used for |
|---|---|---|
| [10] | He K. et al., *Deep residual learning for image recognition*, CVPR 2016 | ResNet-18 encoder |
| [11] | Ronneberger O. et al., *U-Net: convolutional networks for biomedical image segmentation*, MICCAI 2015 | segmentation decoder |
| [12] | Redmon J. et al., *You only look once: unified, real-time object detection*, CVPR 2016; Jocher G., Qiu J., *Ultralytics YOLO11* (software, 2024) | structure detection |
| [13] | Selvaraju R.R. et al., *Grad-CAM: visual explanations from deep networks via gradient-based localization*, ICCV 2017 | explainability heatmaps |
| [14] | Gal Y., Ghahramani Z., *Dropout as a Bayesian approximation: representing model uncertainty in deep learning*, ICML 2016 | MC-dropout uncertainty |
| [15] | Guo C. et al., *On calibration of modern neural networks*, ICML 2017 | ECE, temperature scaling |
| [16] | Chen T. et al., *A simple framework for contrastive learning of visual representations (SimCLR)*, ICML 2020 | self-supervised pretraining |
| [17] | Chen Y. et al., *USCL: pretraining deep ultrasound image diagnosis model through video contrastive representation learning*, MICCAI 2021 ([arXiv](https://arxiv.org/abs/2011.13066)) | ultrasound-specific SSL; it beat ImageNet init on POCUS, which our SimCLR did not |
| [18] | Ruder S., *An overview of multi-task learning in deep neural networks*, arXiv:1706.05098 (2017); Kendall A., Gal Y., Cipolla R., *Multi-task learning using uncertainty to weigh losses*, CVPR 2018 | shared-encoder multi-task model |
| [19] | Hendrycks D., Dietterich T., *Benchmarking neural network robustness to common corruptions and perturbations*, ICLR 2019 | robustness curves |
| [20] | Bland J.M., Altman D.G., *Statistical methods for assessing agreement between two methods of clinical measurement*, Lancet 1986 | limits of agreement for HC |
| [21] | Hu E.J. et al., *LoRA: low-rank adaptation of large language models*, ICLR 2022; Dettmers T. et al., *QLoRA: efficient finetuning of quantized LLMs*, NeurIPS 2023 | VLM fine-tuning on a T4 |
| [22] | Qwen Team (Bai S. et al.), *Qwen3-VL technical report*, arXiv:2511.21631 (2025) ([arXiv](https://arxiv.org/abs/2511.21631)) | base vision-language model |

## E. Vision-language models and trustworthy AI in fetal ultrasound (recent)

**[23] Maani F. et al.** *FetalCLIP: a visual-language foundation model for fetal ultrasound image analysis.*
arXiv:2502.14807 (2025), *preprint*. [arXiv](https://arxiv.org/abs/2502.14807)

- **What it did:** CLIP-style pretraining on about 210k fetal ultrasound image-text pairs, reaching 87.1% F1 on
  zero-shot standard-view classification.
- **For us:** a candidate encoder to replace ImageNet init, since our own SimCLR did not beat ImageNet.

**[24] Sonomate:** a visually grounded language model for fetal ultrasound video understanding. Nature Biomedical
Engineering (2025). [PDF](https://openaccess.sgul.ac.uk/id/eprint/118201/3/s41551-025-01578-3.pdf)

- **What it did:** VQA on fetal ultrasound images and video, with deployment guardrails.

**[25] FetalMind / FetalSigma-1M:** fetal ultrasound report generation. arXiv:2510.12953 (2025), *preprint*.
[arXiv](https://arxiv.org/abs/2510.12953)

- **Finding:** VLMs trained on adult medical images do poorly on fetal scans, which motivates domain fine-tuning
  as in our Part 3.

**[26] Fetal-Gauge:** a VQA benchmark for VLMs in fetal ultrasound (42k images, 93k QA pairs). arXiv:2512.22278
(2025), *preprint*. [arXiv](https://arxiv.org/abs/2512.22278)

- **For us:** shows that our evaluation style (QA exact match by question type) matches how VLMs are evaluated in
  this field.

---

## How FetalVision is positioned (for the survey's "research gap" paragraph)

Prior work handles plane classification [3, 8, 9], head segmentation and biometry [2, 5] and, recently,
vision-language reporting [23–26], but usually **one task at a time**. Most papers also report a single accuracy
number with **no uncertainty or calibration analysis**, which limits their usefulness for
clinical use. FetalVision combines four things on the dataset of [1]:

1. **A leakage-free, patient-grouped evaluation.** Image-level splits inflate results.
2. **One multi-task model** for plane, segmentation and structure presence, compared fairly against single-task
   models on accuracy, efficiency and calibration.
3. **Trust signals:**
   - MC-dropout [14] with a fixed review budget;
   - calibration [15];
   - a label-prior consistency check;
   - a plane-quality score;
   - Grad-CAM [13];
   - robustness curves [19].
4. **A label-grounded VLM report** [21, 22] that is restricted to facts the annotations prove, with no diagnostic
   language.

This builds on the open problem identified in [3]: fine-grained brain-plane recognition is still hard.
