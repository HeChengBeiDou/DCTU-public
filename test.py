import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from dctu.data import SegmentationDataset, split_hw
from dctu.metrics import Confusion, dice_coeff
from dctu.model import UNetMultiTask, load_state_dict_flexible


def save_gray(array: np.ndarray, path: Path) -> None:
    Image.fromarray(array.astype(np.uint8), mode="L").save(path)


def save_overlap(pred: np.ndarray, target: np.ndarray, path: Path) -> None:
    rgb = np.zeros((*target.shape, 3), dtype=np.uint8)
    rgb[(pred == 1) & (target == 1)] = (0, 255, 0)
    rgb[(pred == 1) & (target == 0)] = (255, 0, 0)
    rgb[(pred == 0) & (target == 1)] = (0, 0, 255)
    Image.fromarray(rgb, mode="RGB").save(path)


@torch.no_grad()
def test(args: argparse.Namespace) -> None:
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    dataset = SegmentationDataset(args.test_images, args.test_masks, image_size=split_hw(args.image_size), channels=args.channels)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = UNetMultiTask(in_channels=args.channels, seg_classes=1, bilinear=args.bilinear).to(device)
    load_state_dict_flexible(model, args.checkpoint, device)
    model.eval()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.save_predictions:
        (output_dir / "predict").mkdir(exist_ok=True)
        (output_dir / "mask").mkdir(exist_ok=True)
        (output_dir / "overlap").mkdir(exist_ok=True)

    rows = []
    confusion = Confusion()
    for batch in tqdm(loader, desc="Test", unit="batch"):
        images = batch["image"].to(device=device, dtype=torch.float32)
        masks = batch["mask"].to(device=device, dtype=torch.float32)
        names = batch["sample_name"]
        probs = torch.sigmoid(model(images)["seg"])
        preds = (probs > args.threshold).float()
        for index, name in enumerate(names):
            pred = preds[index, 0].cpu().numpy().astype(np.uint8)
            target = masks[index, 0].cpu().numpy().astype(np.uint8)
            dice = float(dice_coeff(preds[index], masks[index]).cpu())
            confusion.update(pred, target)
            rows.append({"sample": name, "dice": f"{dice:.6f}"})
            if args.save_predictions:
                save_gray(pred * 255, output_dir / "predict" / f"{name}.png")
                save_gray(target * 255, output_dir / "mask" / f"{name}.png")
                save_overlap(pred, target, output_dir / "overlap" / f"{name}.png")

    summary = confusion.summary()
    summary["dice"] = float(np.mean([float(row["dice"]) for row in rows])) if rows else 0.0

    with (output_dir / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sample", "dice"])
        writer.writeheader()
        writer.writerows(rows)

    with (output_dir / "summary.txt").open("w") as f:
        for key, value in summary.items():
            f.write(f"{key}: {value:.6f}\n")

    for key, value in summary.items():
        print(f"{key}: {value:.6f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DCTU minimal model.")
    parser.add_argument("--test-images", required=True)
    parser.add_argument("--test-masks", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="results/dctu")
    parser.add_argument("--device", default="")
    parser.add_argument("--image-size", nargs=2, type=int, default=None, metavar=("H", "W"))
    parser.add_argument("--channels", type=int, default=3)
    parser.add_argument("--batch-size", "-b", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--bilinear", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    test(parse_args())
