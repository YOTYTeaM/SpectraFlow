# SpectraFlow

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOTYTeaM/SpectraFlow/blob/main/demo.ipynb)

SpectraFlow is a lightweight, single-scale (`1/4`) architecture for single-image motion deblurring. Instead of a multi-scale U-Net backbone, it uses a dual-stream encoder (`DetailStem` + MDTA `GlobalContextEncoder`), an isotropic trunk with integral-image `LocalAvgPool` channel attention to eliminate train/test resolution mismatch, and an ICNR-initialized decoder.

## GoPro Benchmark

Evaluated on the full GoPro test set (1,111 images at `1280x720`). GMACs are measured on `256x256` inputs (`fvcore` for SpectraFlow). SSIM follows the standard GoPro MATLAB protocol (`evaluate_gopro_hide.m`); 2D Python (`skimage`) SSIM is also reported for SpectraFlow.

| Model | PSNR (dB) | SSIM (MATLAB) | SSIM (2D Py) | Params | GMACs (256x256) | Peak VRAM (720p, FP16) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DeepDeblur | 29.08 | 0.914 | - | 11.7M | 336.0 | - |
| SRN-Deblur | 30.26 | 0.934 | - | 8.06M | 94.1 | - |
| RT-Focuser (2025) | 30.67 | 0.9005 | - | 5.85M | 15.76 | - |
| **SpectraFlow v1** (`iter1.26M`) | **30.80** | **0.9393** | 0.9098 | 1.98M | 9.11 | ~178 MB |
| MT-RNN | 31.15 | 0.945 | - | 2.60M | 165.0 | - |
| **SpectraFlow v2** (`iter2.1M`) | **31.21** | **0.9442** | 0.9167 | **1.98M** | **8.75** | ~347 MB |
| MIMO-UNet | 31.73 | 0.951 | - | 6.80M | 67.0 | - |
| NAFNet-width32 | 32.87 | 0.9606 | - | 17.1M | 16.0 | ~544 MB |
| Restormer | 32.92 | 0.961 | - | 26.1M | 140.0 | ~1.29 GB |

- **SpectraFlow v1** (`SpectraFlow_v1_iter1.26M`): 600 epochs (~1.26M crops), configurable `fuse_kernel_size` (`3` default, `1` pointwise), lowest memory footprint (~178 MB at 720p, ~1.57 GB at 4K).
- **SpectraFlow v2** (`SpectraFlow_v2_iter2.1M`): 1,000 epochs (~2.1M crops), `1x1` fuse + 2x `RefineBlock` at full resolution, higher accuracy and lower GMACs.

<p align="center">
  <img src="assets/spectraflow_gopro_benchmark.png" width="49%" />
  <img src="assets/spectraflow_gopro_params.png" width="49%" />
</p>

## Installation

```bash
git clone https://github.com/YOTYTeaM/SpectraFlow.git
cd SpectraFlow
pip install -r requirements.txt
```

For inference only, `torch`, `pillow`, and `numpy` are sufficient.

## Quick Start

### CLI Inference

Pass a pretrained model name (downloaded automatically from GitHub Releases) or a local `.pth` / `.ckpt` file:

```bash
# Single image (auto-downloads SpectraFlow_v2_iter2.1M)
python inference.py --input blur.png --output sharp.png --weights SpectraFlow_v2_iter2.1M --fp16

# Directory of images using v1 (ultra-low VRAM)
python inference.py --input ./blur_dir --output ./sharp_dir --weights SpectraFlow_v1_iter1.26M --fp16

# Local checkpoint
python inference.py --input blur.png --output sharp.png --weights ./SpectraFlow_v2_iter2.1M.pth --version v2
```

### Python API

```python
from PIL import Image
import torch
from models import load_model
from inference import deblur_pil

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_model("SpectraFlow_v2_iter2.1M", device=str(device))
out = deblur_pil(model, Image.open("blur.png"), device, use_fp16=True)
out.save("sharp.png")
```

## Evaluation on GoPro

```bash
python eval_gopro.py --data_dir /path/to/gopro --weights SpectraFlow_v2_iter2.1M
```

## Training

Multi-GPU DDP training (e.g., 2x T4):

```bash
torchrun --standalone --nproc_per_node=2 train.py \
  --data_dir /path/to/gopro \
  --version v2 \
  --epochs 1000 \
  --batch_size 8 \
  --w_ssim 0.25
```

Export clean EMA weights (~8 MB) from a PyTorch Lightning checkpoint:

```bash
python export_weights.py --ckpt runs/spectraflow/checkpoints/best.ckpt --out SpectraFlow_v2_iter2.1M.pth
```

## Pretrained Weights

Upload exported `.pth` files to a GitHub Release tagged `v1.0.0`:
- `SpectraFlow_v1_iter1.26M.pth`
- `SpectraFlow_v2_iter2.1M.pth`
