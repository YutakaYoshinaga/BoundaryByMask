# Boundary-by-Mask: Few-Shot Instance Segmentation with Mask-Conditioned Boundary Learning for Texture-Poor Industrial Parts

> **Status:** Accepted to the 2026 IEEE/RSJ International Conference on
> Intelligent Robots and Systems (**IROS 2026**).

Public, single-path implementation of the Boundary-by-Mask (BbM) method.

This directory is intentionally separate from the experimental code. It keeps
the numerical operations used by the experiments, while removing sweeps,
ablations, dataset-specific paths, evaluation runners, and duplicated scripts.

## Method

The implementation follows the four blocks in Fig. 2 of the paper:

1. **Offline / Object** — DINOv3 features inside the reference masks are
   averaged and L2-normalized into an object prototype.
2. **Offline / SDF** — color instance masks are converted to truncated,
   normalized signed distance fields. A frozen SAM2 encoder and a pixel-wise
   MLP7 head learn the SDF from a few reference pairs.
3. **Online / Object** — DINOv3 cosine similarity localizes the corresponding
   object region in each query image.
4. **Online / SDF** — the trained head predicts an SDF. Connected components
   above the reference-calibrated seed threshold initialize an SDF- and
   image-gradient-guided watershed reconstruction.

Changing only the reference masks changes the instance definition. For
example, object-level color masks train object segmentation, while part-level
color masks train part segmentation.

## Data layout

Place a few paired reference images and masks in `data/train`, and query images
in `data/query`:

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

The repository includes a small test dataset in this layout so the training and
inference commands can be exercised immediately after setup.

Each reference image and mask must have the same stem. For compatibility with
the experiment dataset, `part_<image-stem>.png` is also accepted.

Mask format:

- black `(0, 0, 0)` is background;
- every non-black color is one instance;
- instances that should be learned as separate surfaces must use different
  colors;
- image and mask dimensions must match.

## Installation

Python 3.10+ and an NVIDIA GPU with CUDA-capable PyTorch are recommended.
Create and activate a virtual environment first. For example, with Conda:

```bash
conda create -n bbm python=3.11 -y
conda activate bbm
```

Install the PyTorch build appropriate for your CUDA environment by following
the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).
Then install the remaining dependencies and BbM:

```bash
cd BoundaryByMask
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

`requirements.txt` installs the
[official SAM 2 implementation](https://github.com/facebookresearch/sam2).
Download the SAM2.1 Hiera Large checkpoint from that project, then set its path
in `config.yaml`:

```yaml
sam2_config: configs/sam2.1/sam2.1_hiera_l.yaml
sam2_checkpoint: /absolute/path/to/sam2.1_hiera_large.pt
```

The DINOv3 weights are downloaded from Hugging Face automatically on the first
training or inference run. Internet access is therefore required on first use.

To verify the installation:

```bash
python -c "import bbm, cv2, sam2, torch, transformers; print('BbM setup OK')"
```

## Train from a few references

```bash
cd BoundaryByMask
python train.py --data data --config config.yaml --output artifacts
```

Training writes:

```text
artifacts/
├── bbm_sdf_head.pth       # trained MLP7 weights
├── object_prototype.npy   # DINOv3 reference descriptor
└── metadata.json          # SDF clip radius, calibrated tau, and configuration
```

The published default uses MLP7, AdamW, learning rate `3e-4`, Smooth-L1 loss,
and automatic reference-based seed-threshold calibration.

## Inference

```bash
python infer.py \
  --data data \
  --config config.yaml \
  --artifacts artifacts \
  --output outputs
```

Important outputs are:

```text
outputs/
├── labels/         # uint16 instance-ID maps; 0 is background
├── color/          # deterministic instance-color visualization
├── overlay/        # color masks overlaid on the query RGB image
├── instances/      # one binary PNG per predicted instance
└── sdf/            # predicted SDF arrays and visualizations
```

## Configuration

`config.yaml` contains the complete public configuration. The defaults follow
the paper and the experiment implementation. For a normal training/inference
run, the SAM2 paths are the main settings that need adjustment:

```yaml
sam2_config: configs/sam2.1/sam2.1_hiera_l.yaml
sam2_checkpoint: /path/to/sam2.1_hiera_large.pt
```

Other settings include the training epochs, encoder input sizes, object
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

## Paper

Accepted to the **2026 IEEE/RSJ International Conference on Intelligent
Robots and Systems (IROS 2026)**.

Yutaka Yoshinaga, Naoya Chiba, and Koichi Hashimoto,
"Boundary-by-Mask: Few-Shot Instance Segmentation with Mask-Conditioned
Boundary Learning for Texture-Poor Industrial Parts," arXiv:2606.21594, 2026.

## Reproducibility notes

- The SAM2 and DINOv3 encoders remain frozen.
- The SDF convention is positive inside, negative outside, and zero at an
  instance boundary.
- The SDF truncation radius is estimated from the reference masks using the
  same adaptive rule as the experiment code.
- `tau_object` is selected from reference predictions only; query masks are
  never used.
- CUDA kernels may exhibit small nondeterministic differences, as in the
  original experiments.
