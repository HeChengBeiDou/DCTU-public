import argparse
import logging
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dctu.data import SegmentationDataset, split_hw
from dctu.metrics import dice_coeff
from dctu.model import UNetMultiTask, load_state_dict_flexible


def update_ema_weights(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ema_param, param in zip(ema_model.parameters(), model.parameters()):
            ema_param.mul_(decay).add_(param.detach(), alpha=1.0 - decay)
        for ema_buffer, buffer in zip(ema_model.buffers(), model.buffers()):
            if ema_buffer.dtype.is_floating_point:
                ema_buffer.mul_(decay).add_(buffer.detach(), alpha=1.0 - decay)
            else:
                ema_buffer.copy_(buffer)


def extract_patches(tensor: torch.Tensor, patch_k: int) -> torch.Tensor:
    batch, channels, height, width = tensor.shape
    patch_h = height // patch_k
    patch_w = width // patch_k
    patches = F.unfold(tensor, kernel_size=(patch_h, patch_w), stride=(patch_h, patch_w))
    patches = patches.view(batch, channels, patch_h, patch_w, -1)
    patches = patches.permute(0, 4, 1, 2, 3)
    return patches.reshape(-1, channels, patch_h, patch_w)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float) -> tuple[float, float]:
    model.eval()
    dice_values: list[float] = []
    loss_values: list[float] = []
    criterion = nn.BCELoss()
    for batch in loader:
        images = batch["image"].to(device=device, dtype=torch.float32)
        masks = batch["mask"].to(device=device, dtype=torch.float32)
        logits = model(images)["seg"]
        probs = torch.sigmoid(logits)
        preds = (probs > threshold).float()
        loss_values.append(float(criterion(probs, masks).cpu()))
        for index in range(preds.shape[0]):
            dice_values.append(float(dice_coeff(preds[index], masks[index]).cpu()))
    model.train()
    return float(np.mean(dice_values)), float(np.mean(loss_values))


def train(args: argparse.Namespace) -> None:
    from dctu.topology_loss import TopLoss

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    image_size = split_hw(args.image_size)

    train_set = SegmentationDataset(args.train_images, args.train_masks, image_size=image_size, channels=args.channels)
    val_set = SegmentationDataset(args.val_images, args.val_masks, image_size=image_size, channels=args.channels)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = UNetMultiTask(in_channels=args.channels, seg_classes=1, bilinear=args.bilinear).to(device)
    ema_model = UNetMultiTask(in_channels=args.channels, seg_classes=1, bilinear=args.bilinear).to(device)
    if args.load:
        load_state_dict_flexible(model, args.load, device)
    ema_model.load_state_dict(model.state_dict())

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-8)
    topo_optimizer = torch.optim.Adam(ema_model.parameters(), lr=args.lr, weight_decay=1e-8)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=10)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    pixel_criterion = nn.BCELoss(reduction="none")
    topo_loss_fn = TopLoss(remain_num=args.remain_num)

    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    prior_mu = torch.tensor(0.0, device=device)
    prior_var = torch.tensor(1.0, device=device)
    best_dice = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_losses: list[float] = []
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", unit="batch")
        for batch in progress:
            images = batch["image"].to(device=device, dtype=torch.float32)
            masks = batch["mask"].to(device=device, dtype=torch.float32)

            update_ema_weights(ema_model, model, args.ema_decay)

            if epoch > args.pixel_only_epochs:
                topo_predictions = []
                for _ in range(args.num_topo_updates):
                    topo_logits = ema_model(images)["seg"]
                    topo_probs = torch.sigmoid(topo_logits)
                    pred_resize = F.interpolate(topo_probs, (64, 64), mode="bilinear", align_corners=False)
                    true_resize = F.interpolate(masks, (64, 64), mode="nearest")
                    topo_terms = [
                        topo_loss_fn(pred_resize[i, 0].contiguous(), true_resize[i, 0].contiguous())
                        for i in range(pred_resize.shape[0])
                    ]
                    topo_loss = torch.stack(topo_terms).sum() * args.alpha
                    scaler.scale(topo_loss).backward()
                    scaler.step(topo_optimizer)
                    scaler.update()
                    topo_optimizer.zero_grad(set_to_none=True)
                    topo_predictions.append(topo_probs.detach())

                variance = torch.var(torch.stack(topo_predictions, dim=0), dim=0, unbiased=False)
                variance[torch.isnan(variance)] = 0
                vals = variance[masks > 0.5]
                if vals.numel() > 0:
                    batch_mu = vals.mean()
                    batch_var = vals.var(unbiased=False)
                else:
                    batch_mu = prior_mu.detach()
                    batch_var = prior_var.detach()
                prior_mu = (1.0 - args.prior_beta) * prior_mu + args.prior_beta * batch_mu.detach()
                prior_var = (1.0 - args.prior_beta) * prior_var + args.prior_beta * batch_var.detach()
                prior_var = torch.clamp(prior_var, min=1e-6)
                z = (variance - prior_mu) / (torch.sqrt(prior_var) + 1e-6)
                weight = (1.0 + 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0))) * masks).detach()
            else:
                weight = torch.ones_like(masks)

            logits = model(images)["seg"]
            probs = torch.sigmoid(logits)
            pixel_loss = (pixel_criterion(probs, masks) * weight).mean()
            local_topo_loss = torch.tensor(0.0, device=device)

            if epoch > args.pixel_only_epochs:
                pred_patches = extract_patches(probs, args.patch_k)
                true_patches = extract_patches(masks, args.patch_k)
                patch_area = float(true_patches.shape[2] * true_patches.shape[3])
                keep = true_patches.sum(dim=(1, 2, 3)) / patch_area >= args.patch_fg_threshold
                pred_patches = pred_patches[keep]
                true_patches = true_patches[keep]
                if pred_patches.shape[0] > 0:
                    patch_terms = [
                        topo_loss_fn(pred_patches[i, 0].contiguous(), true_patches[i, 0].contiguous())
                        for i in range(pred_patches.shape[0])
                    ]
                    local_topo_loss = torch.stack(patch_terms).mean()

            total_loss = args.pixel_weight * pixel_loss + (1.0 - args.pixel_weight) * args.local_topo_weight * local_topo_loss
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            epoch_losses.append(float(total_loss.detach().cpu()))
            progress.set_postfix(loss=f"{epoch_losses[-1]:.4f}")

        val_dice, val_loss = evaluate(model, val_loader, device, args.threshold)
        scheduler.step(val_loss)
        logging.info(
            "epoch=%d train_loss=%.4f val_dice=%.4f val_loss=%.4f",
            epoch,
            float(np.mean(epoch_losses)),
            val_dice,
            val_loss,
        )

        torch.save(model.state_dict(), checkpoint_dir / "last.pth")
        if val_dice >= best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), checkpoint_dir / "best_dice.pth")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train DCTU minimal model.")
    parser.add_argument("--train-images", required=True)
    parser.add_argument("--train-masks", required=True)
    parser.add_argument("--val-images", required=True)
    parser.add_argument("--val-masks", required=True)
    parser.add_argument("--output-dir", default="runs/dctu")
    parser.add_argument("--load", default="")
    parser.add_argument("--device", default="")
    parser.add_argument("--image-size", nargs=2, type=int, default=None, metavar=("H", "W"))
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--epochs", "-e", type=int, default=300)
    parser.add_argument("--batch-size", "-b", type=int, default=10)
    parser.add_argument("--lr", "-l", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--bilinear", action="store_true")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--num-topo-updates", type=int, default=3)
    parser.add_argument("--pixel-only-epochs", type=int, default=1)
    parser.add_argument("--pixel-weight", type=float, default=0.9)
    parser.add_argument("--local-topo-weight", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--patch-k", type=int, default=4)
    parser.add_argument("--patch-fg-threshold", type=float, default=0.2)
    parser.add_argument("--prior-beta", type=float, default=0.01)
    parser.add_argument("--remain-num", type=int, default=5)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
