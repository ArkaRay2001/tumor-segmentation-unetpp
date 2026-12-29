# Brain tumour segmentation with UNet++ and CBAM

Segments three brain tumour sub-regions in multi-modal MRI (BraTS 2020): enhancing tumour, peritumoral edema and necrotic core. A UNet++ with CBAM attention and deep supervision, trained in PyTorch on Kaggle.

## Results (validation set, from the notebook's saved outputs)

| Setup | Dice | IoU |
|---|---|---|
| Single model (1 epoch run shown in the notebook) | 0.709 | 0.557 |
| Checkpoint ensemble + flip test-time augmentation | 0.826 | 0.708 |

Model size: 8.97M trainable parameters.

## How it works
- **Model:** UNet++ (nested skip connections), 4 input channels (MRI modalities), 3 output masks, 32 base filters
- **Attention:** CBAM channel + spatial attention blocks
- **Deep supervision:** losses on several decoder depths for steadier training
- **Loss:** Focal + Dice + BCE, to handle the small tumour regions
- **Augmentation:** rotation, flips, brightness/contrast, Gaussian and Rician noise, bias-field simulation
- **Training:** mixed precision (AMP), gradient clipping, OneCycleLR
- **Inference:** averages several checkpoints, each with original, horizontal-flip and vertical-flip passes

## Run it
1. Open `segmentation-final (1).ipynb` on Kaggle with a GPU.
2. Add the dataset `brats2020-training-data` (the notebook reads `/kaggle/input/brats2020-training-data/BraTS2020_training_data/content/data`, .h5 slices).
3. Run all cells. `pip install monai` runs in the first cell.

Requirements: Python 3.8+, PyTorch, MONAI, OpenCV, h5py.

## License
MIT
