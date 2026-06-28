import gudhi as gd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _empty_diag(device: torch.device) -> torch.Tensor:
    return torch.empty((0, 2), dtype=torch.float32, device=device)


def _barcode_lengths(diag: torch.Tensor) -> torch.Tensor:
    if diag.numel() == 0:
        return torch.empty((0,), dtype=torch.float32, device=diag.device)
    return diag[:, 1] - diag[:, 0]


class TopLoss(nn.Module):
    def __init__(self, remain_num: int = 5) -> None:
        super().__init__()
        self.remain_num = remain_num

    def _alpha_diagrams(self, pts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if pts.shape[0] < 2:
            return _empty_diag(pts.device), _empty_diag(pts.device)

        try:
            complex_ = gd.AlphaComplex(points=pts.detach().cpu().numpy())
            simplex_tree = complex_.create_simplex_tree()
            simplex_tree.compute_persistence()
            pairs = simplex_tree.persistence_pairs()
        except Exception:
            return _empty_diag(pts.device), _empty_diag(pts.device)

        h0_pairs = [item for item in pairs if len(item[0]) == 1 and len(item[1]) > 0]
        h1_pairs = [item for item in pairs if len(item[0]) == 2 and len(item[1]) == 3]

        diag0 = _empty_diag(pts.device)
        if h0_pairs:
            births = torch.tensor([item[0] for item in h0_pairs], dtype=torch.long, device=pts.device)
            deaths = torch.tensor([item[1] for item in h0_pairs], dtype=torch.long, device=pts.device)
            h0_birth = torch.zeros((len(h0_pairs), 1), dtype=torch.float32, device=pts.device)
            h0_death = torch.norm((pts[deaths[:, 1]] - pts[deaths[:, 0]]).float(), dim=-1, keepdim=True)
            diag0 = torch.cat([h0_birth, h0_death], dim=1)

        diag1 = _empty_diag(pts.device)
        if h1_pairs:
            births = torch.tensor([item[0] for item in h1_pairs], dtype=torch.long, device=pts.device)
            deaths = torch.tensor([item[1] for item in h1_pairs], dtype=torch.long, device=pts.device)
            h1_birth = torch.norm((pts[births[:, 1]] - pts[births[:, 0]]).float(), dim=-1, keepdim=True)
            d01 = torch.norm((pts[deaths[:, 1]] - pts[deaths[:, 0]]).float(), dim=-1, keepdim=True)
            d12 = torch.norm((pts[deaths[:, 1]] - pts[deaths[:, 2]]).float(), dim=-1, keepdim=True)
            d20 = torch.norm((pts[deaths[:, 2]] - pts[deaths[:, 0]]).float(), dim=-1, keepdim=True)
            h1_death = torch.max(d01, torch.max(d12, d20))
            diag1 = torch.cat([h1_birth, h1_death], dim=1)

        return diag0, diag1

    def _diagrams_from_maps(self, pred_map: torch.Tensor, true_map: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        true_np = true_map.detach().cpu().numpy().astype(np.uint8)
        coords = np.argwhere(true_np > 0)
        if coords.size == 0:
            empty = _empty_diag(pred_map.device)
            return [empty, empty], [empty.clone(), empty.clone()]

        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0) + 1
        y, x, h, w = int(y0), int(x0), int(y1 - y0), int(x1 - x0)
        true_box = true_map[y : y + h, x : x + w]
        pred_box = pred_map[y : y + h, x : x + w]

        kernel = torch.ones((1, 1, 3, 3), dtype=true_box.dtype, device=true_box.device)
        kernel[:, :, 1, 1] = 0
        neighbor_count = F.conv2d(true_box[None, None], kernel, padding=1).squeeze(0).squeeze(0)
        true_box = true_box * (0.8 + (0.2 / 8.0) * neighbor_count)

        keep = torch.stack(torch.where(true_box > 0), dim=1)
        if keep.numel() == 0:
            empty = _empty_diag(pred_map.device)
            return [empty, empty], [empty.clone(), empty.clone()]

        height, width = true_box.shape
        yy = torch.arange(height, dtype=torch.float32, device=pred_map.device) / max(float(true_map.shape[0]), 1.0)
        xx = torch.arange(width, dtype=torch.float32, device=pred_map.device) / max(float(true_map.shape[0]), 1.0)
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")

        true_pts = torch.stack([grid_y, grid_x, true_box.float()], dim=-1)
        pred_pts = torch.stack([grid_y, grid_x, pred_box.float()], dim=-1)
        true_pts = true_pts[keep[:, 0], keep[:, 1]]
        pred_pts = pred_pts[keep[:, 0], keep[:, 1]]

        true_diag0, true_diag1 = self._alpha_diagrams(true_pts)
        pred_diag0, pred_diag1 = self._alpha_diagrams(pred_pts)
        return [pred_diag0, pred_diag1], [true_diag0, true_diag1]

    def _diagram_loss(self, pred_diags: list[torch.Tensor], true_diags: list[torch.Tensor], anchor: torch.Tensor) -> torch.Tensor:
        total = anchor.sum() * 0.0
        used_dims = 0
        for pred_diag, true_diag in zip(pred_diags, true_diags):
            pred_lengths = _barcode_lengths(pred_diag)
            true_lengths = _barcode_lengths(true_diag)
            pred_valid = torch.isfinite(pred_lengths)
            true_valid = torch.isfinite(true_lengths)
            pred_diag = pred_diag[pred_valid]
            true_diag = true_diag[true_valid]
            pred_lengths = pred_lengths[pred_valid]
            true_lengths = true_lengths[true_valid]
            k = min(self.remain_num, pred_lengths.numel(), true_lengths.numel())
            if k == 0:
                continue

            pred_lengths_sorted, pred_idx = torch.topk(pred_lengths, k=k, largest=True, sorted=True)
            true_lengths_sorted, true_idx = torch.topk(true_lengths, k=k, largest=True, sorted=True)
            pred_sorted = pred_diag[pred_idx]
            true_sorted = true_diag[true_idx]

            endpoint_loss = torch.mean((pred_sorted[:, 0] - true_sorted[:, 0]) ** 2)
            endpoint_loss = endpoint_loss + torch.mean((pred_sorted[:, 1] - true_sorted[:, 1]) ** 2)
            length_loss = torch.mean((pred_lengths_sorted - true_lengths_sorted) ** 2)
            total = total + endpoint_loss + length_loss
            used_dims += 1

        if used_dims == 0:
            return total
        return total / used_dims

    def forward(self, pred_map: torch.Tensor, true_map: torch.Tensor) -> torch.Tensor:
        pred_diags, true_diags = self._diagrams_from_maps(pred_map, true_map)
        return self._diagram_loss(pred_diags, true_diags, pred_map)
