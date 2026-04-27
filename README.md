# DDFU-Net PyTorch Reproduction

This repository is a runnable PyTorch reconstruction of the paper-level design of **DDFU-Net: Dual-Domain Fusion Unfolding Network for Compressed Sensing MRI**.

The implementation follows the manuscript description:

- 9-stage AMP-style unfolding by default.
- Image-domain Reconstruction Module (IRM).
- K-space Reconstruction Module (KRM) with complex-valued convolution, magnitude/phase decomposition, SE attention, and k-space data consistency.
- Fusion Attention Module (FAM) with cross-domain Q/K/V feature interaction.
- Dual-domain loss: image MSE + k-space MSE.
- 2D Gaussian and 1D Cartesian masks.

> Note: the manuscript does not specify every engineering detail such as hidden channel width, exact block depth, initialization, and data storage format. These are exposed as arguments and may need to be tuned to match the original experiments exactly.

## Environment

```bash
conda create -n ddfu python=3.10 -y
conda activate ddfu
pip install -r requirements.txt
```

Run a quick smoke test:

```bash
python smoke_test.py
```

## Data format

The dataset loader supports:

1. `.npy` or `.npz` image files containing a 2D real image, a 2D complex image, or a `[2,H,W]` real/imag tensor.
2. `.h5` files with a `kspace` key. If the k-space is multi-coil `[coil,H,W]`, the current fallback uses a simple coil average. For strict multi-coil reproduction, replace this with sensitivity-map-based coil combination.

Expected output from the loader:

- `image`: fully sampled target image, `[2,H,W]`
- `kspace`: fully sampled target k-space, `[2,H,W]`
- `y`: undersampled k-space, `[2,H,W]`
- `mask`: sampling mask, `[1,H,W]`

## Training examples

Gaussian mask, 10x acceleration:

```bash
python train.py \
  --data_root /path/to/train_data \
  --mask_type gaussian2d \
  --accel 10 \
  --image_size 256 \
  --stages 9 \
  --feat_ch 32 \
  --batch_size 2 \
  --epochs 50 \
  --lr 1e-4 \
  --lambda_img 0.5 \
  --lambda_k 0.5 \
  --save_dir runs/ddfu_gaussian10x
```

Cartesian mask, 10x acceleration:

```bash
python train.py \
  --data_root /path/to/train_data \
  --mask_type cartesian1d \
  --accel 10 \
  --save_dir runs/ddfu_cartesian10x
```

## Testing

```bash
python test.py \
  --data_root /path/to/test_data \
  --ckpt runs/ddfu_gaussian10x/best.pt \
  --mask_type gaussian2d \
  --accel 10 \
  --save_recon outputs/recon_gaussian10x
```

## Important places to modify

- `ddfu_net/model.py`: network architecture.
- `ddfu_net/datasets.py`: dataset reading keys and normalization.
- `ddfu_net/masks.py`: mask generation policy.
- `ddfu_net/losses.py`: image-domain and k-space loss.

## Known limitations of this reconstruction

- The exact original hidden channels, layer counts, and attention implementation were not fully specified in the manuscript.
- The FAM uses a lightweight cross-gated attention for memory efficiency rather than a full spatial Transformer attention matrix.
- The H5 loader includes a simple fallback for multi-coil k-space. For true multi-coil experiments, implement coil sensitivity estimation and SENSE/ESPIRiT-style data consistency.
