import os

os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")
os.environ.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import argparse
import copy
import glob
import math
from datetime import timedelta

import albumentations as A
import cv2
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torchvision
from albumentations.pytorch import ToTensorV2
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from pytorch_lightning.strategies import DDPStrategy
from pytorch_msssim import SSIM
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from torchmetrics.image import StructuralSimilarityIndexMeasure

from models import build_model

cv2.setNumThreads(0)
torch.set_float32_matmul_precision("high")


def _read_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _pair_key(path: str):
    return os.path.basename(os.path.dirname(os.path.dirname(path))), os.path.basename(path)


class GoProDataset(Dataset):
    def __init__(self, root_dir: str, split: str = "train", mode: str = "train", crop_size: int = 256, stride: int = 1):
        data_dir = os.path.join(root_dir, split)
        blur = sorted(glob.glob(os.path.join(data_dir, "*", "blur", "*.png")))
        sharp = sorted(glob.glob(os.path.join(data_dir, "*", "sharp", "*.png")))

        assert len(blur) > 0, f"No images found in {data_dir}"
        assert len(blur) == len(sharp), "Blur/sharp count mismatch"
        assert all(_pair_key(b) == _pair_key(s) for b, s in zip(blur, sharp)), "Blur/sharp pairs misaligned"

        self.blur_paths = blur[::stride]
        self.sharp_paths = sharp[::stride]

        if mode == "train":
            aug = [
                A.RandomCrop(height=crop_size, width=crop_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
            ]
        elif mode == "val":
            aug = []
        else:
            raise ValueError(mode)

        self.transform = A.Compose(
            aug + [A.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)), ToTensorV2()],
            additional_targets={"target": "image"},
        )

    def __len__(self) -> int:
        return len(self.blur_paths)

    def __getitem__(self, index: int):
        blur = _read_rgb(self.blur_paths[index])
        sharp = _read_rgb(self.sharp_paths[index])
        out = self.transform(image=blur, target=sharp)
        return out["image"], out["target"]


class PSNRLoss(nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
        self.scale = 10.0 / math.log(10.0)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse = (pred.float() - target.float()).pow(2).flatten(1).mean(dim=1)
        return self.scale * torch.log(mse + self.eps).mean()


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        diff = x.float() - y.float()
        return torch.sqrt(diff * diff + self.eps * self.eps).mean()


def quantize(x: torch.Tensor) -> torch.Tensor:
    return (x.float().clamp(0.0, 1.0) * 255.0).round() / 255.0


def psnr_per_image(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = (pred.float() - target.float()).pow(2).flatten(1).mean(dim=1)
    return -10.0 * torch.log10(mse.clamp_min(1e-10))


class SpectraLit(pl.LightningModule):
    def __init__(
        self,
        version: str = "v2",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        warmup_steps: int = 1000,
        w_ssim: float = 0.25,
        use_psnr_loss: bool = True,
        ema_decay: float = 0.999,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = build_model(version)
        self.ema_decay = ema_decay
        self.ema_model = copy.deepcopy(self.model) if ema_decay > 0 else None
        if self.ema_model is not None:
            self.ema_model.requires_grad_(False)
            self.ema_model.eval()

        self.psnr_loss = PSNRLoss()
        self.charb = CharbonnierLoss()
        self.ssim_loss_fn = SSIM(data_range=1.0, size_average=True, channel=3, nonnegative_ssim=True)
        self.val_ssim = StructuralSimilarityIndexMeasure(data_range=1.0)

    def eval_model(self) -> nn.Module:
        if self.ema_model is not None:
            self.ema_model.eval()
            return self.ema_model
        return self.model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _loss(self, pred: torch.Tensor, sharp: torch.Tensor):
        with torch.amp.autocast("cuda", enabled=False):
            p, t = pred.float(), sharp.float()
            base_loss = self.psnr_loss(p, t) if self.hparams.use_psnr_loss else self.charb(p, t)
            total = base_loss
            loss_ssim = p.new_zeros(())
            if self.hparams.w_ssim > 0:
                loss_ssim = 1.0 - self.ssim_loss_fn(p, t)
                total = total + self.hparams.w_ssim * loss_ssim
        return total, base_loss, loss_ssim

    def training_step(self, batch, batch_idx):
        blur, sharp = batch
        pred = self(blur)
        loss, base_loss, loss_ssim = self._loss(pred, sharp)

        self.log("train_loss", loss, prog_bar=True)
        self.log("train/base_loss", base_loss)
        if self.hparams.w_ssim > 0:
            self.log("train/ssim_loss", loss_ssim)
        with torch.no_grad():
            self.log("train_psnr", psnr_per_image(pred.float().clamp(0, 1), sharp).mean())
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.ema_model is not None:
            d = self.ema_decay
            with torch.no_grad():
                for p_ema, p in zip(self.ema_model.parameters(), self.model.parameters()):
                    p_ema.mul_(d).add_(p.detach(), alpha=1.0 - d)
                for b_ema, b in zip(self.ema_model.buffers(), self.model.buffers()):
                    b_ema.copy_(b)

    def validation_step(self, batch, batch_idx):
        blur, sharp = batch
        pred = quantize(self.eval_model()(blur))
        n = blur.shape[0]
        self.log("val_psnr", psnr_per_image(pred, sharp).mean(), on_step=False, on_epoch=True, prog_bar=True, batch_size=n, sync_dist=True)
        with torch.amp.autocast("cuda", enabled=False):
            self.val_ssim.update(pred.float(), sharp.float())
        self.log("val_ssim", self.val_ssim, on_step=False, on_epoch=True, prog_bar=True, batch_size=n)

    def configure_optimizers(self):
        decay, no_decay = [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or name.endswith("gamma") or name.endswith("temperature"):
                no_decay.append(p)
            else:
                decay.append(p)

        opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": self.hparams.weight_decay},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=self.hparams.lr,
            betas=(0.9, 0.9),
        )

        total = self.trainer.estimated_stepping_batches
        warm = min(self.hparams.warmup_steps, max(1, total // 10))
        min_ratio = 1e-6 / self.hparams.lr

        def lr_lambda(step: int) -> float:
            if step < warm:
                return (step + 1) / warm
            t = (step - warm) / max(1, total - warm)
            return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))

        sched = LambdaLR(opt, lr_lambda)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


class SampleImages(pl.Callback):
    def __init__(self, dataset: Dataset, out_dir: str, n_images: int = 4, size: int = 384, every: int = 5):
        super().__init__()
        self.dataset = dataset
        self.out_dir = os.path.join(out_dir, "samples")
        self.indices = np.linspace(0, len(dataset) - 1, n_images).astype(int).tolist()
        self.size = size
        self.every = every
        self.calls = 0

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        self.calls += 1
        if (self.calls - 1) % self.every != 0:
            return

        if trainer.is_global_zero:
            eval_net = pl_module.eval_model()
            eval_net.eval()
            rows = []
            with torch.no_grad():
                for i in self.indices:
                    blur, sharp = self.dataset[i]
                    h, w = blur.shape[-2:]
                    s = min(self.size, h, w)
                    t, l = (h - s) // 2, (w - s) // 2
                    blur_c, sharp_c = blur[:, t:t + s, l:l + s], sharp[:, t:t + s, l:l + s]
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=pl_module.device.type == "cuda"):
                        pred = eval_net(blur_c[None].to(pl_module.device))[0].float().clamp(0, 1).cpu()
                    rows.append(torch.cat([blur_c, pred, sharp_c], dim=2))
            grid = torch.cat(rows, dim=1)
            os.makedirs(self.out_dir, exist_ok=True)
            save_path = os.path.join(self.out_dir, f"epoch_{trainer.current_epoch:03d}.png")
            torchvision.utils.save_image(grid, save_path)
            if isinstance(trainer.logger, WandbLogger):
                trainer.logger.log_image(key="samples", images=[save_path])

        trainer.strategy.barrier()


def main():
    parser = argparse.ArgumentParser(description="Train SpectraFlow on GoPro.")
    parser.add_argument("--data_dir", required=True, help="GoPro root directory")
    parser.add_argument("--out_dir", default="./runs/spectraflow")
    parser.add_argument("--version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--run_name", default="spectraflow_v2_gopro")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=8, help="Per-GPU batch size")
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--w_ssim", type=float, default=0.25)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--val_stride", type=int, default=5)
    parser.add_argument("--val_every", type=int, default=5)
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume from")
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument("--wandb_id", default=None, help="W&B run ID for resuming")
    args = parser.parse_args()

    pl.seed_everything(42, workers=True)
    train_ds = GoProDataset(args.data_dir, "train", "train", crop_size=args.crop_size)
    val_ds = GoProDataset(args.data_dir, "test", "val", stride=args.val_stride)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=2, shuffle=False,
        num_workers=min(2, args.num_workers), pin_memory=True,
    )

    system = SpectraLit(version=args.version, lr=args.lr, w_ssim=args.w_ssim)
    ckpt_cb = ModelCheckpoint(
        dirpath=os.path.join(args.out_dir, "checkpoints"),
        filename="spectra-{epoch:03d}-{val_psnr:.2f}",
        monitor="val_psnr", mode="max", save_top_k=3, save_last=True,
    )

    if args.wandb:
        logger = WandbLogger(
            project="SpectraFlow_GoPro", save_dir=args.out_dir, name=args.run_name,
            id=args.wandb_id, resume="must" if args.wandb_id else None,
        )
    else:
        logger = CSVLogger(save_dir=args.out_dir, name=args.run_name)

    n_gpus = torch.cuda.device_count()
    strategy = DDPStrategy(find_unused_parameters=False, timeout=timedelta(minutes=30)) if n_gpus > 1 else "auto"

    trainer = pl.Trainer(
        accelerator="gpu" if n_gpus > 0 else "cpu",
        devices=n_gpus if n_gpus > 0 else 1,
        strategy=strategy,
        max_epochs=args.epochs,
        logger=logger,
        callbacks=[ckpt_cb, LearningRateMonitor(logging_interval="step"), SampleImages(val_ds, args.out_dir)],
        precision="16-mixed" if n_gpus > 0 else "32-true",
        gradient_clip_val=0.5,
        gradient_clip_algorithm="norm",
        check_val_every_n_epoch=args.val_every,
        log_every_n_steps=50,
    )
    trainer.fit(system, train_loader, val_loader, ckpt_path=args.resume)

    full_ds = GoProDataset(args.data_dir, "test", "val", stride=1)
    full_loader = DataLoader(full_ds, batch_size=2, shuffle=False, num_workers=min(2, args.num_workers), pin_memory=True)
    trainer.validate(system, dataloaders=full_loader, ckpt_path="best")


if __name__ == "__main__":
    main()
