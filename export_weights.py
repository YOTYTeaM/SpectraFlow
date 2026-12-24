import argparse
import torch


def main():
    parser = argparse.ArgumentParser(description="Extract clean EMA weights from a Lightning checkpoint.")
    parser.add_argument("--ckpt", required=True, help="Path to Lightning .ckpt file")
    parser.add_argument("--out", required=True, help="Output .pth path (e.g. SpectraFlow_v2_iter2.1M.pth)")
    parser.add_argument("--fp16", action="store_true", help="Save floating-point weights in float16")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt.get("state_dict", ckpt)
    prefix = "ema_model." if any(k.startswith("ema_model.") for k in sd) else "model."
    clean_sd = {}
    for k, v in sd.items():
        if k.startswith(prefix):
            clean_sd[k[len(prefix):]] = v.half() if (args.fp16 and v.is_floating_point()) else v

    torch.save(clean_sd, args.out)
    print(f"Exported {len(clean_sd)} tensors (prefix='{prefix}') -> {args.out}")


if __name__ == "__main__":
    main()
