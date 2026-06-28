from dataclasses import dataclass

import numpy as np
import torch


def dice_coeff(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred = pred.reshape(-1).float()
    target = target.reshape(-1).float()
    inter = torch.dot(pred, target)
    denom = pred.sum() + target.sum()
    if denom.item() == 0:
        denom = 2 * inter
    return (2 * inter + eps) / (denom + eps)


@dataclass
class Confusion:
    tp: int = 0
    tn: int = 0
    fp: int = 0
    fn: int = 0

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        pred = pred.astype(bool)
        target = target.astype(bool)
        self.tp += int(np.logical_and(pred, target).sum())
        self.tn += int(np.logical_and(~pred, ~target).sum())
        self.fp += int(np.logical_and(pred, ~target).sum())
        self.fn += int(np.logical_and(~pred, target).sum())

    def summary(self) -> dict[str, float]:
        eps = np.spacing(1)
        return {
            "accuracy": (self.tp + self.tn) / (self.tp + self.tn + self.fp + self.fn + eps),
            "iou": self.tp / (self.tp + self.fp + self.fn + eps),
            "precision": self.tp / (self.tp + self.fp + eps),
            "recall": self.tp / (self.tp + self.fn + eps),
            "f1": (2 * self.tp) / (2 * self.tp + self.fp + self.fn + eps),
        }

