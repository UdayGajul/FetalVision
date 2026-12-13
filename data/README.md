# Data

The dataset is not included in this repository. Download the 8 ZIP files and `Readme.txt` from Zenodo:
<https://zenodo.org/records/8265464>

Put them in `data/raw/`, then run:

```sh
python3 src/prepare_data.py
```

This creates `data/fv/`: grayscale images, masks, YOLO labels and the patient-grouped split.

**Source:** M. Alzubaidi et al., "Large-scale annotation dataset for fetal head biometry in ultrasound images,"
*Data in Brief*, vol. 51, 109708, 2023. doi: 10.1016/j.dib.2023.109708. Licence: CC BY 4.0.
