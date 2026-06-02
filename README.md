# Brain MRI Ventricle Segmentation — Alzheimer's Risk Screening

A U-Net trained on brain MRI scans to automatically segment the ventricles and use their size as a rough indicator for Alzheimer's risk. Enlarged ventricles are a known marker of brain atrophy, which is associated with Alzheimer's disease progression.

---

## What this does

1. Trains a U-Net on 49 paired MRI scans + segmentation masks
2. Predicts a binary mask that highlights the ventricle region on new scans
3. Measures how much of the image is ventricle (the "ventricle ratio")
4. Classifies each scan into a risk tier based on that ratio

Risk thresholds (calibrated to the dataset distribution):

| Risk level    | Ventricle ratio | What it means                              |
|---------------|-----------------|--------------------------------------------|
| Low           | < 0.45%         | Ventricle size looks normal                |
| Moderate      | 0.45% – 1.0%    | Mildly enlarged, follow-up recommended     |
| High          | > 1.0%          | Significantly enlarged, consult specialist |

> This is a screening tool only. Results should always be reviewed by a medical professional.

---

## Files

```
mri_data/
├── unet_mri_tumor_segmentation.ipynb   ← main notebook (training + inference)
├── model_sp.py                         ← U-Net architecture
├── data_sp.py                          ← data loading and augmentation helpers
└── unet_mri.keras                      ← saved model weights (~355 MB)
```

### Data folder (not committed)

```
mri/
├── train/
│   ├── image-gray/   ← grayscale MRI scans (PNG)
│   └── label/        ← corresponding segmentation masks (PNG)
└── test/             ← unlabelled scans to run inference on
    └── predicted_masks/  ← output: masks saved here after inference
```

---

## How to run

**Set up the environment**

```bash
source tf_env/bin/activate
```

Or if you're starting fresh:

```bash
python -m venv tf_env
source tf_env/bin/activate
pip install tensorflow keras scikit-image opencv-python matplotlib jupyter
```

**Open the notebook**

```bash
jupyter notebook unet_mri_tumor_segmentation.ipynb
```

Run the cells top to bottom. The notebook is split into clear sections:

1. Load helpers (`model_sp`, `data_sp`)
2. Load and match image-mask pairs from `mri/train/`
3. Preview a few pairs to sanity-check the data
4. Build the U-Net
5. Train for 100 epochs — best weights auto-saved to `unet_mri.keras`
6. Plot the loss/accuracy curve
7. Load the saved model and run inference on a single test scan
8. Batch inference across all files in `mri/test/`
9. Save predicted masks to `mri/test/predicted_masks/`

---

## Model details

- Architecture: 4-level U-Net (encoder-decoder with skip connections)
- Input: 256×256 grayscale
- Output: 256×256 binary mask (sigmoid activation)
- Loss: binary cross-entropy
- Optimizer: Adam (lr = 1e-4)
- Training data: 49 matched pairs, batch size 2, 100 epochs
- Augmentation: rotation, shifts, shear, zoom, horizontal flip

---

## Sample results (test set)

Out of 15 test scans run through the trained model:

- 6 Low risk
- 7 Moderate risk
- 2 High risk

The notebook also produces a visual grid showing each scan alongside its predicted mask and a red overlay highlighting the detected ventricle region.

---

## Dataset

The scans follow OASIS naming conventions (`sub-OAS3xxxx_ses-...`). Only images that had a matching label file were used for training (49 out of a larger pool).
