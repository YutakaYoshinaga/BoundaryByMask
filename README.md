<h1 align="center">
Boundary-by-Mask: Few-Shot Instance Segmentation with Mask-Conditioned
Boundary Learning for Texture-Poor Industrial Parts
</h1>

<p align="center">
    Yutaka Yoshinaga · Naoya Chiba · Koichi Hashimoto
</p>

<p align="center">
    <sup>1</sup>Tohoku University · <sup>2</sup>Osaka University
</p>

<h3 align="center">IROS 2026 Accepted Paper</h3>

<p align="center">
    <a href="https://yutakayoshinaga.github.io/BoundaryByMask-website/">Project Page</a>
    |
    <a href="https://github.com/YutakaYoshinaga/BoundaryByMask">Code</a>
    |
    <a href="https://arxiv.org/abs/2606.21594">arXiv</a>
    |
    IEEE Paper Coming Soon
</p>

<p align="center">
    <img src="./docs/assets/method-overview.jpg" width="90%">
</p>

## Introduction

This repository provides a public, single-path implementation of
**Boundary-by-Mask (BbM)**. BbM performs few-shot instance segmentation for
texture-poor industrial parts by learning mask-conditioned boundaries from a
small number of RGB-mask reference pairs.

The code is intentionally separated from the original experiment directory. It
keeps the same numerical behavior used in the experiments while removing
sweeps, ablations, dataset-specific paths, evaluation runners, and duplicated
scripts.

### Key Components

- **Object localization:** DINOv3 features inside the reference masks are
  averaged into an object prototype and matched to query images.
- **Boundary learning:** color instance masks are converted into truncated
  signed distance fields (SDFs), and a lightweight MLP7 head is trained on
  frozen SAM2 features.
- **Instance reconstruction:** the predicted SDF initializes and guides a
  watershed reconstruction to produce instance masks.
- **Mask-conditioned granularity:** replacing the reference masks changes the
  target definition, such as object-level or part-level segmentation.

<p align="center">
    <img src="./docs/assets/qualitative-results.jpg" width="90%">
</p>

## Prepare

Python 3.10+ and an NVIDIA GPU with CUDA-capable PyTorch are recommended.

Create an environment:

```bash
conda create -n bbm python=3.11 -y
conda activate bbm
```

Install PyTorch for your CUDA environment by following the
[official PyTorch installation guide](https://pytorch.org/get-started/locally/).
Then install the remaining dependencies and BbM:

```bash
cd BoundaryByMask
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Download the SAM2.1 Hiera Large checkpoint from the
[official SAM 2 repository](https://github.com/facebookresearch/sam2), then set
its path in `config.yaml`:

```yaml
sam2_config: configs/sam2.1/sam2.1_hiera_l.yaml
sam2_checkpoint: /absolute/path/to/sam2.1_hiera_large.pt
```

DINOv3 weights are downloaded from Hugging Face automatically on the first
training or inference run. Internet access is required for that first run.

Verify the installation:

```bash
python -c "import bbm, cv2, sam2, torch, transformers; print('BbM setup OK')"
```

## Quick Start

The repository includes a small test dataset under `data/`, so the full
training and inference workflow can be exercised immediately after setup.

Train BbM from the provided reference pairs:

```bash
python train.py --data data --config config.yaml --output artifacts
```

Run inference on the query images:

```bash
python infer.py \
  --data data \
  --config config.yaml \
  --artifacts artifacts \
  --output outputs
```

Important outputs are written to:

```text
outputs/
├── labels/         # uint16 instance-ID maps; 0 is background
├── color/          # deterministic instance-color visualization
├── overlay/        # color masks overlaid on the query RGB image
├── instances/      # one binary PNG per predicted instance
└── sdf/            # predicted SDF arrays and visualizations
```

Training artifacts are written to:

```text
artifacts/
├── bbm_sdf_head.pth       # trained MLP7 weights
├── object_prototype.npy   # DINOv3 reference descriptor
└── metadata.json          # SDF clip radius, calibrated tau, and configuration
```

## Data Layout

Place paired reference images and masks in `data/train`, and query images in
`data/query`:

```text
data/
├── train/
│   ├── images/
│   │   ├── image_001.png
│   │   └── image_002.png
│   └── masks/
│       ├── image_001.png
│       └── image_002.png
└── query/
    └── images/
        ├── query_001.png
        └── query_002.png
```

Each reference image and mask must have the same stem. For compatibility with
the experiment dataset, `part_<image-stem>.png` is also accepted.

Mask format:

- black `(0, 0, 0)` is background;
- every non-black color is one instance;
- instances that should be learned as separate surfaces must use different
  colors;
- image and mask dimensions must match.

## Method

The implementation follows the four blocks in the paper:

1. **Offline / Object:** DINOv3 features inside the reference masks are
   averaged and L2-normalized into an object prototype.
2. **Offline / SDF:** color instance masks are converted to truncated,
   normalized signed distance fields. A frozen SAM2 encoder and a pixel-wise
   MLP7 head learn the SDF from a few reference pairs.
3. **Online / Object:** DINOv3 cosine similarity localizes the corresponding
   object region in each query image.
4. **Online / SDF:** the trained head predicts an SDF. Connected components
   above the reference-calibrated seed threshold initialize an SDF- and
   image-gradient-guided watershed reconstruction.

The published default uses MLP7, AdamW, learning rate `3e-4`, Smooth-L1 loss,
and automatic reference-based seed-threshold calibration.

## Configuration

`config.yaml` contains the complete public configuration. For a normal
training/inference run, the SAM2 paths are the main settings that need
adjustment:

```yaml
sam2_config: configs/sam2.1/sam2.1_hiera_l.yaml
sam2_checkpoint: /path/to/sam2.1_hiera_large.pt
```

Other settings include training epochs, encoder input sizes, object
localization threshold, watershed seed threshold, and minimum instance area.

## Tests

Run the lightweight unit tests without loading the large encoders:

```bash
python -m pytest -q
```

Install `pytest` first if it is not already available:

```bash
python -m pip install pytest
```

## Citation

If you find this work useful, please cite:

```bibtex
@misc{yoshinaga2026boundary,
  title         = {Boundary-by-Mask: Few-Shot Instance Segmentation with
                   Mask-Conditioned Boundary Learning for Texture-Poor
                   Industrial Parts},
  author        = {Yoshinaga, Yutaka and Chiba, Naoya and Hashimoto, Koichi},
  year          = {2026},
  eprint        = {2606.21594},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2606.21594},
  url           = {https://arxiv.org/abs/2606.21594},
  note          = {Accepted to IROS 2026}
}
```

## Reproducibility Notes

- The SAM2 and DINOv3 encoders remain frozen.
- The SDF convention is positive inside, negative outside, and zero at an
  instance boundary.
- The SDF truncation radius is estimated from the reference masks using the
  same adaptive rule as the experiment code.
- `tau_object` is selected from reference predictions only; query masks are
  never used.
- CUDA kernels may exhibit small nondeterministic differences, as in the
  original experiments.
