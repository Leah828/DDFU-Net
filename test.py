from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ddfu_net import DDFUNet
from ddfu_net.datasets import MRIDataset
from ddfu_net.metrics import psnr, ssim_simple
from ddfu_net.fft import complex_abs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate DDFU-Net reproduction")
    p.add_argument("--data_root", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--mask_type", type=str, default="gaussian2d", choices=["gaussian2d", "cartesian1d"])
    p.add_argument("--accel", type=float, default=10.0)
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--stages", type=int, default=9)
    p.add_argument("--feat_ch", type=int, default=32)
    p.add_argument("--save_recon", type=str, default=None, help="Optional folder to save magnitude reconstructions as .pt")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    model_args = ckpt.get("args", {})
    stages = int(model_args.get("stages", args.stages))
    feat_ch = int(model_args.get("feat_ch", args.feat_ch))
    model = DDFUNet(num_stages=stages, feat_ch=feat_ch).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    ds = MRIDataset(args.data_root, mask_type=args.mask_type, accel=args.accel, image_size=args.image_size)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
    if args.save_recon:
        Path(args.save_recon).mkdir(parents=True, exist_ok=True)

    psnrs, ssims = [], []
    for i, batch in enumerate(tqdm(loader, desc="Testing")):
        y = batch["y"].to(device)
        mask = batch["mask"].to(device)
        target = batch["image"].to(device)
        recon = model(y, mask)
        psnrs.append(psnr(recon, target))
        ssims.append(ssim_simple(recon, target))
        if args.save_recon:
            mag = complex_abs(recon)[0, 0].cpu()
            torch.save(mag, Path(args.save_recon) / f"recon_{i:05d}.pt")
    print(f"PSNR: {sum(psnrs)/len(psnrs):.3f} dB")
    print(f"SSIM: {sum(ssims)/len(ssims):.4f}")


if __name__ == "__main__":
    main()
