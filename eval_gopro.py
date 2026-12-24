import argparse
import glob
import math
import os

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from skimage.metrics import structural_similarity as skimage_ssim
from tqdm import tqdm

from models import load_model


def calc_psnr_uint8(pred: np.ndarray, gt: np.ndarray) -> float:
    mse = float(np.mean((pred.astype(np.float64) - gt.astype(np.float64)) ** 2))
    return 100.0 if mse < 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse)


def calc_matlab_ssim_3d(pred: np.ndarray, gt: np.ndarray) -> float:
    """Equivalent to MATLAB ssim(uint8_pred, uint8_gt) used in evaluate_gopro_hide.m."""
    x = pred.astype(np.float64)
    y = gt.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    kw = dict(sigma=1.5, mode="nearest", truncate=2.0)

    mu_x = gaussian_filter(x, **kw)
    mu_y = gaussian_filter(y, **kw)
    sig_x2 = np.maximum(gaussian_filter(x * x, **kw) - mu_x * mu_x, 0.0)
    sig_y2 = np.maximum(gaussian_filter(y * y, **kw) - mu_y * mu_y, 0.0)
    sig_xy = gaussian_filter(x * y, **kw) - mu_x * mu_y

    smap = ((2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sig_x2 + sig_y2 + c2))
    return float(np.mean(smap))


def calc_python_ssim_2d(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(skimage_ssim(pred, gt, data_range=255, channel_axis=2, gaussian_weights=True, sigma=1.5, use_sample_covariance=False))


@torch.no_grad()
def deblur_np(model: torch.nn.Module, rgb: np.ndarray, device: torch.device) -> np.ndarray:
    x = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        y = model(x)
    return y[0].float().clamp(0.0, 1.0).mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Evaluate SpectraFlow on the GoPro test set.")
    parser.add_argument("--data_dir", required=True, help="Path to GoPro root directory containing test/")
    parser.add_argument("--weights", default="SpectraFlow_v2_iter2.1M", help="Pretrained name or local weights path")
    parser.add_argument("--version", choices=["v1", "v2"], default=None)
    parser.add_argument("--stride", type=int, default=1, help="Subsample stride (1 = all 1,111 test images)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_model(args.weights, version=args.version, device=str(device))

    test_dir = os.path.join(args.data_dir, "test")
    blur_paths = sorted(glob.glob(os.path.join(test_dir, "*", "blur", "*.png")))[::args.stride]
    sharp_paths = sorted(glob.glob(os.path.join(test_dir, "*", "sharp", "*.png")))[::args.stride]
    assert len(blur_paths) > 0 and len(blur_paths) == len(sharp_paths), "Invalid GoPro test directory"

    psnrs, ssim_mat, ssim_py = [], [], []
    for bp, sp in tqdm(zip(blur_paths, sharp_paths), total=len(blur_paths)):
        blur = cv2.cvtColor(cv2.imread(bp), cv2.COLOR_BGR2RGB)
        gt = cv2.cvtColor(cv2.imread(sp), cv2.COLOR_BGR2RGB)
        pred = deblur_np(model, blur, device)

        psnrs.append(calc_psnr_uint8(pred, gt))
        ssim_mat.append(calc_matlab_ssim_3d(pred, gt))
        ssim_py.append(calc_python_ssim_2d(pred, gt))

    print(f"Evaluated {len(psnrs)} GoPro test images ({args.weights})")
    print(f"PSNR:             {np.mean(psnrs):.3f} dB")
    print(f"SSIM (MATLAB 3D): {np.mean(ssim_mat):.4f}")
    print(f"SSIM (Python 2D): {np.mean(ssim_py):.4f}")


if __name__ == "__main__":
    main()
