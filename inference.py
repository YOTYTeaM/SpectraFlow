import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from models import PRETRAINED_MODELS, load_model

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@torch.no_grad()
def deblur_pil(model: torch.nn.Module, img: Image.Image, device: torch.device, use_fp16: bool = False) -> Image.Image:
    arr = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_fp16 and device.type == "cuda")):
        y = model(x)
    out = y[0].float().clamp(0.0, 1.0).mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(out)


def main():
    parser = argparse.ArgumentParser(description="Run SpectraFlow deblurring on an image or directory.")
    parser.add_argument("--input", required=True, help="Input image path or directory")
    parser.add_argument("--output", required=True, help="Output image path or directory")
    parser.add_argument(
        "--weights",
        default="SpectraFlow_v2_iter2.1M",
        help=f"Pretrained name ({', '.join(PRETRAINED_MODELS)}) or local .pth/.ckpt path",
    )
    parser.add_argument("--version", choices=["v1", "v2"], default=None, help="Model version for local checkpoints")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fp16", action="store_true", help="Enable FP16 autocast on CUDA")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = load_model(args.weights, version=args.version, device=str(device))

    in_path = Path(args.input)
    out_path = Path(args.output)

    if in_path.is_dir():
        out_path.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in in_path.iterdir() if p.suffix.lower() in IMG_EXTS)
        for p in files:
            out_img = deblur_pil(model, Image.open(p), device, use_fp16=args.fp16)
            out_img.save(out_path / p.name)
            print(f"Saved: {out_path / p.name}")
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_img = deblur_pil(model, Image.open(in_path), device, use_fp16=args.fp16)
        out_img.save(out_path)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
