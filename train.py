from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from ddfu_net import DDFUNet
from ddfu_net.datasets import MRIDataset
from ddfu_net.losses import total_loss
from ddfu_net.metrics import psnr, ssim_simple


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DDFU-Net reproduction")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--save_dir", type=str, default="runs/ddfu_net")
    p.add_argument("--mask_type", type=str, default="gaussian2d", choices=["gaussian2d", "cartesian1d"])
    p.add_argument("--accel", type=float, default=10.0)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--stages", type=int, default=9)
    p.add_argument("--feat_ch", type=int, default=32)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lambda_img", type=float, default=0.5)
    p.add_argument("--lambda_k", type=float, default=0.5)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--max_slices_per_file", type=int, default=None)
    p.add_argument("--amp", action="store_true", help="Use torch.cuda.amp mixed precision")
    return p.parse_args()


@torch.no_grad()
def evaluate(model: DDFUNet, loader: DataLoader, device: torch.device) -> tuple[float, float, float]:
    model.eval()
    losses, psnrs, ssims = [], [], []
    for batch in loader:
        y = batch["y"].to(device)
        mask = batch["mask"].to(device)
        target_img = batch["image"].to(device)
        target_k = batch["kspace"].to(device)
        recon = model(y, mask)
        loss = total_loss(recon, target_img, target_k)
        losses.append(float(loss.item()))
        psnrs.append(psnr(recon, target_img))
        ssims.append(ssim_simple(recon, target_img))
    return sum(losses) / max(1, len(losses)), sum(psnrs) / max(1, len(psnrs)), sum(ssims) / max(1, len(ssims))


def main() -> None:
    args = parse_args()
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = MRIDataset(
        args.data_root,
        mask_type=args.mask_type,
        accel=args.accel,
        image_size=args.image_size,
        max_slices_per_file=args.max_slices_per_file,
    )
    n_val = max(1, int(len(ds) * args.val_fraction))
    n_train = len(ds) - n_val
    train_ds, val_ds = random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(2026))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = DDFUNet(num_stages=args.stages, feat_ch=args.feat_ch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")

    best_psnr = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        running = 0.0
        for batch in pbar:
            y = batch["y"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            target_img = batch["image"].to(device, non_blocking=True)
            target_k = batch["kspace"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                recon = model(y, mask)
                loss = total_loss(recon, target_img, target_k, args.lambda_img, args.lambda_k)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            running += float(loss.item())
            pbar.set_postfix(loss=running / (pbar.n + 1))

        val_loss, val_psnr, val_ssim = evaluate(model, val_loader, device)
        print(f"[VAL] epoch={epoch} loss={val_loss:.6f} PSNR={val_psnr:.3f} SSIM={val_ssim:.4f}")
        ckpt = {"model": model.state_dict(), "args": vars(args), "epoch": epoch, "val_psnr": val_psnr, "val_ssim": val_ssim}
        torch.save(ckpt, save_dir / "last.pt")
        if val_psnr > best_psnr:
            best_psnr = val_psnr
            torch.save(ckpt, save_dir / "best.pt")
            print(f"Saved best checkpoint to {save_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
