# Brain tumour segmentation with UNet++ and CBAM

Segments three brain tumour sub-regions in multi-modal MRI (BraTS 2020): enhancing tumour, peritumoral edema and necrotic core. A UNet++ with CBAM attention and deep supervision, trained in PyTorch on Kaggle.

## Results (validation set, from the notebook's saved outputs)

| Setup | Dice | IoU |
|---|---|---|
| Single model (1 epoch run shown in the notebook) | 0.709 | 0.557 |
| Checkpoint ensemble + flip test-time augmentation | 0.826 | 0.708 |

Model size: 8.97M trainable parameters. Dice and IoU are pooled over all three masks.

**Limitation:** the train/validation split is by 2D slice, not by patient, so slices from the same patient can appear in both sets. The validation scores are therefore optimistic. A patient-level split is the next fix.

![Ensemble prediction on one validation slice](docs/sample_prediction.png)

*Ensemble prediction on one validation slice, from the notebook's saved output: the input scan, each predicted region, the ground truth and the combined prediction.*

## How it works
- **Model:** UNet++ (nested skip connections), 4 input channels (MRI modalities), 3 output masks, 32 base filters
- **Attention:** CBAM channel + spatial attention blocks
- **Deep supervision:** losses on several decoder depths for steadier training
- **Loss:** Focal + Dice + BCE, to handle the small tumour regions
- **Augmentation:** rotation, flips, brightness/contrast, Gaussian and Rician noise, bias-field simulation
- **Training:** mixed precision (AMP), gradient clipping, OneCycleLR
- **Inference:** averages several checkpoints, each with original, horizontal-flip and vertical-flip passes

## Run it
1. Open `brats2020_unetpp_cbam.ipynb` on Kaggle with a GPU.
2. Add the dataset `brats2020-training-data` (the notebook reads `/kaggle/input/brats2020-training-data/BraTS2020_training_data/content/data`, .h5 slices).
3. Run all cells.

Requirements: Python 3.10+ and the packages in `requirements.txt` (`pip install -r requirements.txt`; Kaggle has them pre-installed).

## License
MIT
