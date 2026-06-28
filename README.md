# DCTU Minimal

Minimal PyTorch implementation of Distribution-Calibrated Topology Uncertainty
(DCTU) for topology-aware tubular structure segmentation.

## Abstract

Topological correctness is critical for tubular structure segmentation, where
discontinuities, missing branches, or spurious connections may affect clinical
interpretation and downstream quantitative analysis. Persistent homology
(PH)-based methods have been introduced to improve structural consistency by
explicitly regularizing topological properties. However, existing topology-aware
methods commonly enforce deterministic topology constraints on predictions,
which may overlook the distributional uncertainty of topology-induced structural
instability across different images.

We propose a Distribution-Calibrated Topology Uncertainty (DCTU) framework for
topology-aware tubular structure segmentation. Rather than localizing topology
errors at fixed pixel positions, DCTU models the global distribution of
topology-induced structural instability and uses the calibrated distributional
response to adjust the strength of segmentation supervision. A localized PH
constraint based on alpha complexes is integrated as a complementary regional
topology regularizer to model vessel continuity in geometric scale space. The
inference architecture of the backbone network is unchanged.

## Structure

Expected dataset layout:

```text
DRIVE/
  train/
    images/
    masks/
  val/
    images/
    masks/
  test/
    images/
    masks/
```

Image and mask files must share the same stem, for example `01.png` and
`01.png`.

## Install

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py \
  --train-images /path/to/DRIVE/train/images \
  --train-masks /path/to/DRIVE/train/masks \
  --val-images /path/to/DRIVE/val/images \
  --val-masks /path/to/DRIVE/val/masks \
  --output-dir runs/dctu
```

Default hyperparameters match the experiment script: Adam, learning rate
`1e-3`, `300` epochs, EMA decay `0.999`, `3` topology updates, local patch
topology weight `0.1`, and validation threshold `0.5`.

## Test

```bash
python test.py \
  --test-images /path/to/DRIVE/test/images \
  --test-masks /path/to/DRIVE/test/masks \
  --checkpoint runs/dctu/checkpoints/best_dice.pth \
  --output-dir results/dctu
```
