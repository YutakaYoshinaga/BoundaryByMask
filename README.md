<h1 align="center">Boundary-by-Mask</h1>

<p align="center"><strong>Few-Shot Instance Segmentation with Mask-Conditioned Boundary Learning<br>for Texture-Poor Industrial Parts</strong></p>

<p align="center">Yutaka Yoshinaga<sup>1</sup> · Naoya Chiba<sup>2</sup> · Koichi Hashimoto<sup>1</sup><br>
<sup>1</sup>Tohoku University · <sup>2</sup>Osaka University</p>

<p align="center"><strong>IROS 2026</strong> &nbsp;·&nbsp; pp. 10304–10311</p>

<p align="center">
<a href="https://ieeexplore.ieee.org/abstract/document/11776242"><strong>IEEE Paper</strong></a> ·
<a href="https://yutakayoshinaga.github.io/BoundaryByMask-website/">Project Page</a> ·
<a href="https://yutakayoshinaga.github.io/BoundaryByMask-website/#method">Video (51 s)</a> ·
<a href="https://github.com/YutakaYoshinaga/BoundaryByMask">Code</a> ·
<a href="./data/">Sample data</a> ·
<a href="https://arxiv.org/abs/2606.21594">arXiv</a> ·
<a href="#citation">BibTeX</a>
</p>

<a href="https://yutakayoshinaga.github.io/BoundaryByMask-website/"><img src="./docs/assets/teaser.jpg" width="100%" alt="A pile of screws, the predicted signed distance field, and individual instance masks"></a>
<p align="center"><em>RGB input &nbsp; → &nbsp; Signed distance field &nbsp; → &nbsp; Instance masks</em></p>

## Introduction

**Boundary-by-Mask (BbM)** performs few-shot instance segmentation for
texture-poor industrial parts from a small number of RGB images and color
instance masks. It trains a lightweight boundary-prediction head on frozen
SAM2 features and uses DINOv3 for object localization.

To change the segmentation target, such as whole objects or individual parts,
change the reference masks and retrain the head.

<p align="center">
    <img src="./docs/assets/qualitative-results.jpg" width="90%">
</p>

## Few-shot performance

BbM reaches **0.43 COCO AP (50–95) with two reference pairs**, matching YOLOv11-seg with five. At ten pairs, BbM scores 0.53 and YOLOv11-seg scores 0.55.

<p align="center"><img src="./docs/assets/reference-ap.svg" width="49%" alt="AP versus number of reference pairs"><img src="./docs/assets/trainable.svg" width="49%" alt="66K trainable parameters for BbM versus 10.1M for YOLOv11-seg small"></p>

[Table II](https://ieeexplore.ieee.org/abstract/document/11776242) uses YOLOv11-seg (m) for one reference and (s) for two, five and ten. The parameter comparison is for the small variant and counts only trainable weights.

## Installation

Python 3.10+ is required. An NVIDIA GPU with CUDA-enabled PyTorch is recommended.
Install PyTorch 2.5.1+ and torchvision 0.20.1+ to meet SAM2 requirements.

Create an environment:

```bash
conda create -n bbm python=3.11 -y
conda activate bbm
```

Install PyTorch for your CUDA environment by following the
[official PyTorch installation guide](https://pytorch.org/get-started/locally/).
Then install the remaining dependencies and BbM:

```bash
git clone https://github.com/YutakaYoshinaga/BoundaryByMask.git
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

Before running BbM, request access to
[`facebook/dinov3-vitb16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)
on Hugging Face and accept its access conditions. Once access is granted,
authenticate with a token from that account that can read the model:

```bash
hf auth login
```

DINOv3 weights are downloaded automatically on the first run and cached locally.
Internet access and model access are required for that download.

Check that the packages can be imported (this does not load model weights):

```bash
python -c "import bbm, cv2, sam2, torch, transformers; print('BbM setup OK')"
```

## Quick Start

The repository includes 10 reference image/mask pairs and one query image under
`data/`. Run the commands below from the repository root after completing setup.
This sample demonstrates training and inference; it is not the full evaluation
dataset used for the paper.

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

Each reference image and mask must have the same filename stem (for example,
`image_001.jpg` and `image_001.png`). `part_<image-stem>.png` is also accepted,
as in the bundled sample.

Mask format:

- black `(0, 0, 0)` is background;
- use one distinct foreground color per instance within each image;
- instances that should be learned as separate surfaces must use different
  colors;
- image and mask dimensions must match;
- save masks as lossless PNGs with solid colors and no antialiasing;
- avoid near-black colors and similar colors: preprocessing removes dark pixels
  and quantizes each RGB channel in steps of 8.

Mask preprocessing also smooths boundaries and removes small regions, so very
thin or small annotated parts may be removed. Query images do not need masks.
Replace the sample references with your own paired images and masks, then rerun
training and inference.

## Configuration

For the bundled sample, start with `config.yaml` and set the SAM2 checkpoint
path as described in Installation. Relative checkpoint paths are resolved from
the directory containing the configuration file.

For your own data, the main settings are:

| Setting | Default | Purpose |
| --- | --- | --- |
| `epochs` | `100` | Number of training epochs. |
| `target_long_side` | `1792` | SAM2 input size; larger inputs require more memory. Keep this consistent between training and inference. |
| `dino_threshold` | `null` | Object-localization similarity threshold; `null` uses the 60th percentile. |
| `min_instance_area` | `10000` | Minimum seed and output-instance area in original-image pixels. Smaller objects may require a lower value. |
| `tau_grow` | `0.0` | SDF threshold that limits watershed growth. |

The SDF seed threshold (`tau_object`) is calibrated on reference images during
training and saved in `artifacts/metadata.json`. Inference reads that saved value;
`tau_object_fallback` is used only if it is missing. Very small seeds are also
filtered internally, so lowering `min_instance_area` alone may not retain them.
Use the same encoder settings and checkpoints for training and inference.

## Method

[Watch the 51-second walkthrough](https://yutakayoshinaga.github.io/BoundaryByMask-website/#method)

![Offline adaptation and online inference](./docs/assets/method-overview.jpg)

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

Both encoders remain frozen. SDF targets are normalized to `[-1, 1]`, with
positive values inside and negative values outside. The truncation radius and
seed threshold are estimated from references without query masks. CUDA operations
may introduce small differences between runs.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{yoshinaga2026boundary,
  author = {Yoshinaga, Yutaka and Chiba, Naoya and Hashimoto, Koichi},
  title = {Boundary-by-Mask: Few-Shot Instance Segmentation with Mask-Conditioned Boundary Learning for Texture-Poor Industrial Parts},
  booktitle = {2026 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year = {2026},
  pages = {10304--10311},
  doi = {10.1109/IROS61738.2026.11776242}
}
```

## License

The original code and bundled sample data are available under the [MIT License](LICENSE).
SAM2, DINOv3, and their checkpoints are subject to their respective licenses.
The paper and its reproduced figures are not covered by the code license.

<details>
<summary>Development: lightweight unit tests</summary>

These tests do not load the large encoders.

```bash
python -m pip install pytest
python -m pytest -q
```

</details>
