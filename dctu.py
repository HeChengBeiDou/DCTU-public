"""DCTU training for a binary segmentation backbone. Inputs are full images and aligned 0/1 masks."""
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from torch import nn
from torch.nn import functional as F
import copy
import math
import numpy as np
import torch


class DCTU(nn.Module):
    """Call training_loss before the student step and update_teacher immediately after it."""

    def __init__(self, backbone, *, window_seed=17):
        super().__init__()
        self.student = _LogitAdapter(backbone)
        self.window_seed = window_seed
        self._teacher = self._local = None

    @property
    def backbone(self):
        return self.student.backbone

    def forward(self, images):
        return self.student(images)["seg"]

    def _initialize_objectives(self):
        if self._teacher is None:
            self._teacher = ThinCenteredTIUC(self.student, self.window_seed)
            self._local = LocalAlpha()

    def training_loss(self, images, targets, case_ids, *, epoch):
        """case_ids are stable numeric IDs for images with unchanged geometry. Epochs start at 1."""
        if epoch < 1 or not self.training:
            raise ValueError("Call model.train() and use one-based epochs")
        if targets.shape != (len(images), 1, *images.shape[-2:]) or len(case_ids) != len(images):
            raise ValueError("Expected matching images, binary masks and case IDs")
        if not torch.all((targets == 0) | (targets == 1)):
            raise ValueError("Masks must contain only 0 and 1")
        targets = targets.to(dtype=images.dtype)
        self._initialize_objectives()
        weights = self._teacher.sensitivity_weights(images, targets, case_ids) if epoch >= 2 else None
        logits = self(images)
        pixels = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        bce = pixels.mean() if weights is None else (weights * pixels).mean()
        probability = logits.sigmoid()
        local = self._local(probability, targets) if epoch >= 31 else bce.new_zeros(())
        edges = skeleton_edge_loss(probability, targets) if epoch >= 2 else bce.new_zeros(())
        loss = bce + 0.1 * local + 0.5 * edges
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite DCTU loss")
        return loss

    def update_teacher(self):
        if self._teacher is None:
            raise RuntimeError("Call training_loss before updating the teacher")
        self._teacher.update_teacher(self.student)

    def get_extra_state(self):
        return {"window_seed": self.window_seed,
                "tiuc": None if self._teacher is None else self._teacher.state_dict()}

    def set_extra_state(self, state):
        if state["window_seed"] != self.window_seed:
            raise ValueError("Checkpoint and model use different window seeds")
        self._teacher = self._local = None
        if state["tiuc"] is not None:
            self._initialize_objectives()
            self._teacher.load_state_dict(state["tiuc"])

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self._teacher is not None:
            self._teacher.teacher._apply(fn)
            if self._teacher.mu is not None:
                self._teacher.mu = fn(self._teacher.mu)
                self._teacher.var = fn(self._teacher.var)
        return self


class _LogitAdapter(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, images):
        output = self.backbone(images)
        logits = output["seg"] if isinstance(output, dict) else output
        if logits.shape != (len(images), 1, *images.shape[-2:]):
            raise ValueError("Expected one foreground logit per input pixel")
        return {"seg": logits}


def _soft_skeleton(image):
    # 2-D soft skeletonization adapted from clDice (MIT notice below).
    def erode(x):
        return torch.minimum(-F.max_pool2d(-x, (3, 1), 1, (1, 0)),
                             -F.max_pool2d(-x, (1, 3), 1, (0, 1)))

    def ridge(x):
        return F.relu(x - F.max_pool2d(erode(x), 3, 1, 1))

    skeleton = ridge(image)
    for _ in range(10):
        image = erode(image)
        delta = ridge(image)
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def skeleton_edge_loss(probability, target):
    """Each annotated 8-neighbor edge is covered only as well as its weaker endpoint."""
    predicted, annotated = _soft_skeleton(probability), _soft_skeleton(target)
    precision = ((predicted * target).sum() + 1) / (predicted.sum() + 1)
    height, width = probability.shape[-2:]
    covered = probability.new_zeros(())
    total = probability.new_zeros(())
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = (..., slice(None, height - dy), slice(max(0, -dx), width - max(0, dx)))
        b = (..., slice(dy, None), slice(max(0, dx), width - max(0, -dx)))
        edge = torch.minimum(annotated[a], annotated[b])
        covered = covered + (edge * torch.minimum(probability[a], probability[b])).sum()
        total = total + edge.sum()
    isolated = ((annotated * probability).sum() + 1) / (annotated.sum() + 1)
    recall = torch.where(total > 0, (covered + 1) / (total + 1), isolated)
    return 1 - 2 * (precision * recall) / (precision + recall)


def _window_starts(length):
    """Cover a native axis with 64-pixel windows at stride 32, including its end."""
    last = length - 64
    return [*range(0, last, 32), last]


def _thin_foreground(mask):
    """GT pixels with inscribed-disk local thickness at most two pixels."""
    from scipy.ndimage import distance_transform_edt

    radius = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    thin = mask.copy()
    for r in np.unique(radius[mask]):
        if 2 * r > 2 + 1e-6:
            # The open disks of radius r cover precisely these pixel centers.
            thin[distance_transform_edt(radius != r) < r - 1e-7] = False
    return thin


class _CaseWindows:
    def __init__(self, target):
        from scipy.ndimage import convolve

        self.mask = target.detach().cpu().numpy() > 0
        height, width = self.mask.shape
        neighbors = np.ones((3, 3), dtype=int)
        neighbors[1, 1] = 0
        density = convolve(self.mask.astype(np.int16), neighbors, mode="constant")
        self.heights = 0.8 + 0.2 * density / 8
        thin = _thin_foreground(self.mask)
        self.origins = tuple(
            (y, x) for y in _window_starts(height) for x in _window_starts(width)
            if self.mask[y:y + 64, x:x + 64].any()
        )
        self.thin_centers = tuple(
            (y, x) for y, x in self.origins if thin[y + 16:y + 48, x + 16:x + 48].any()
        )
        self.cache = {}

    def geometry(self, origin):
        if origin is None:
            return None
        if origin not in self.cache:
            y, x = origin
            row, col = np.nonzero(self.mask[y:y + 64, x:x + 64])
            row, col = row + y, col + x
            geometry = None
            if len(row) >= 2:
                height, width = self.mask.shape
                xy = torch.from_numpy(np.stack((col / width, row / height), axis=1))
                z = torch.from_numpy(self.heights[row, col])
                diagrams = fixed_target_diagrams(torch.cat((xy, z[:, None]), dim=1))
                geometry = row, col, xy, diagrams
            self.cache[origin] = geometry
        return self.cache[origin]


def _window_loss(probability, geometries):
    """Mean Alpha discrepancy across the batch; report whether Adam has a match."""
    values = []
    matched = False
    for p, geometry in zip(probability[:, 0], geometries, strict=True):
        if geometry is None:
            values.append(p[0, 0] * 0)
            continue
        row, col, xy, reference = geometry
        heights = p[row, col].to(device="cpu", dtype=torch.float64)
        predicted = alpha_diagrams(torch.cat((xy, heights[:, None]), dim=1))
        values.append(paper_two_dimension_discrepancy(predicted, reference).to(p.device))
        matched |= any(len(a) and len(b) for a, b in zip(predicted, reference, strict=True))
    return torch.stack(values).mean(), matched


class ThinCenteredTIUC:
    """EMA teacher with a two-step Alpha probe on alternating uniform/thin windows."""

    def __init__(self, student, window_seed):
        self.teacher = copy.deepcopy(student).eval().requires_grad_(False)
        self.rho = 0.999
        self.mu = self.var = None
        self.count = 0
        self.window_seed = window_seed
        self.case_windows = {}
        self.visits = {}
        self.orders = {}

    def prepare_case(self, case_id, target):
        if case_id not in self.case_windows:
            self.case_windows[case_id] = _CaseWindows(target)
        return self.case_windows[case_id]

    def choose_window(self, case_id, target):
        windows = self.prepare_case(case_id, target)
        if not windows.origins:
            return None
        visit = self.visits.get(case_id, 0)
        index, lane = divmod(visit, 2) if windows.thin_centers else (visit, 0)
        options = windows.thin_centers if lane else windows.origins
        cycle, position = divmod(index, len(options))
        key = (case_id, lane)
        if key not in self.orders or self.orders[key][0] != cycle:
            entropy = [self.window_seed, int(case_id), cycle]
            if lane:
                entropy.append(lane)
            rng = np.random.default_rng(np.random.SeedSequence(entropy))
            self.orders[key] = cycle, rng.permutation(len(options))
        self.visits[case_id] = visit + 1
        return options[self.orders[key][1][position]]

    def weights_from_variance(self, variance, target):
        variance = variance.detach()
        if variance.shape != target.shape:
            raise ValueError("The TIUC variance and GT must share the native grid")
        if self.mu is None:
            self.mu, self.var = variance.new_zeros(()), variance.new_ones(())
        support = target > 0
        if support.any():
            var, mean = torch.var_mean(variance[support], correction=0)
            self.mu = 0.99 * self.mu + 0.01 * mean
            self.var = 0.99 * self.var + 0.01 * var
            self.count += 1
        z = (variance - self.mu) / (self.var.sqrt() + 1e-6)
        weights = 1 + target * 0.5 * (1 + torch.erf(z / math.sqrt(2)))
        if not torch.isfinite(weights).all():
            raise RuntimeError("Nonfinite TIUC weights")
        return weights.detach()

    def sensitivity_weights(self, x, target, case_ids):
        if (tuple(x.shape[1:]) not in ((1, 300, 300), (3, 584, 565))
                or target.shape != (len(x), 1, *x.shape[-2:])):
            raise ValueError("Expected aligned native DRIVE RGB or DCA1 grayscale inputs and targets")
        geometries = []
        for case, y in zip(case_ids, target[:, 0], strict=True):
            origin = self.choose_window(case, y)
            geometries.append(self.case_windows[case].geometry(origin))
        probe = copy.deepcopy(self.teacher).eval().requires_grad_(True)
        optimizer = torch.optim.Adam(probe.parameters(), lr=0.001, weight_decay=1e-8)
        predictions = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            p = probe(x)["seg"].sigmoid()
            predictions.append(p.detach())
            loss, matched = _window_loss(p, geometries)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite inner Alpha loss")
            if matched:
                loss.backward()
                grads = [param.grad for param in probe.parameters() if param.grad is not None]
                if not grads or not all(torch.isfinite(g).all() for g in grads):
                    raise RuntimeError("Invalid teacher gradients")
                optimizer.step()
            del p, loss
        with torch.no_grad():
            predictions.append(probe(x)["seg"].sigmoid())
        variance = torch.stack(predictions).var(dim=0, correction=0)
        return self.weights_from_variance(variance, target)

    @torch.no_grad()
    def update_teacher(self, student):
        for teacher, source in zip(self.teacher.parameters(), student.parameters(), strict=True):
            teacher.mul_(self.rho).add_(source, alpha=1 - self.rho)
        for teacher, source in zip(self.teacher.buffers(), student.buffers(), strict=True):
            teacher.copy_(source)
        self.teacher.eval()

    def state_dict(self):
        return dict(teacher=self.teacher.state_dict(), mu=self.mu, var=self.var, count=self.count,
                    rho=self.rho, window_seed=self.window_seed, visits=self.visits.copy())

    def load_state_dict(self, state):
        if state["window_seed"] != self.window_seed or state["rho"] != self.rho:
            raise ValueError("TIUC checkpoint and model use different settings")
        self.teacher.load_state_dict(state["teacher"])
        device = next(self.teacher.parameters()).device
        self.mu = None if state["mu"] is None else state["mu"].to(device)
        self.var = None if state["var"] is None else state["var"].to(device)
        self.count = state["count"]
        self.visits = state["visits"].copy()
        self.orders.clear()


def _alpha_pairs(points):
    """Finite H0/H1 simplex pairs, sorted to give equal-length bars a stable order."""
    import gudhi

    tree = gudhi.AlphaComplex(points=points, precision="exact").create_simplex_tree()
    tree.compute_persistence(homology_coeff_field=2, min_persistence=0)
    pairs = ([], [])
    for birth, death in tree.persistence_pairs():
        q = len(birth) - 1
        if death and q in (0, 1):
            pairs[q].append((tuple(sorted(birth)), tuple(sorted(death))))
    for group in pairs:
        group.sort()
    return tree, pairs


def fixed_target_diagrams(points):
    """A fixed target takes its squared-radius endpoints directly from GUDHI."""
    if points.requires_grad:
        raise ValueError("Target coordinates must be fixed")
    tree, pairs = _alpha_pairs(points.detach().cpu().numpy())
    return tuple(points.new_tensor([[tree.filtration(b), tree.filtration(d)] for b, d in group])
                 .reshape(-1, 2) for group in pairs)


def _rational_sphere(vertices):
    """Exact binary64 circumradius squared and its analytic vertex gradient."""
    v = np.array([[Fraction(float(x)) for x in row] for row in vertices], dtype=object)
    edges = v[1:] - v[0]
    if not len(edges):
        return Fraction(0), v * 0
    gram = edges @ edges.T
    # Exact Gaussian elimination of (E E.T) weights = diag(E E.T) / 2.
    rows = np.column_stack([gram, gram.diagonal() / 2])
    for j in range(len(edges)):
        pivot = next((i for i in range(j, len(rows)) if rows[i, j]), None)
        if pivot is None:
            raise ArithmeticError("Affinely dependent sphere vertices")
        rows[[j, pivot]] = rows[[pivot, j]]
        rows[j] = rows[j] / rows[j, j]
        for i in range(len(rows)):
            if i != j:
                rows[i] = rows[i] - rows[i, j] * rows[j]
    weights = rows[:, -1]
    center = weights @ edges
    gradient = 2 * weights[:, None] * (edges - center)
    return center @ center, np.vstack([-gradient.sum(axis=0), gradient])


class _ExactRadius(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vertices):
        radius, ctx.derivative = _rational_sphere(vertices.detach().cpu().numpy())
        return vertices.new_tensor(float(radius))

    @staticmethod
    def backward(ctx, upstream):
        # Multiply before rounding, including when the upstream derivative is zero.
        gradient = (Fraction(float(upstream)) * ctx.derivative).astype(np.float64)
        if not np.isfinite(gradient).all():
            raise ArithmeticError("Exact radius gradient exceeds float64 range")
        return upstream.new_tensor(gradient)


def _active_spheres(coords, filtration):
    """A simplex inherits a coface's radius when its own circumsphere is inactive."""
    cofaces = {s: [] for s in filtration}
    for s in filtration:
        if len(s) > 1:
            for face in combinations(s, len(s) - 1):
                cofaces[face].append(s)
    active, exact = {}, set()
    for size in range(coords.shape[1] + 1, 0, -1):
        group = sorted(s for s in filtration if len(s) == size)
        if not group:
            continue
        if size == 1:
            active.update((s, s) for s in group)
            continue
        vertices = coords[np.asarray(group)]
        edges = vertices[:, 1:] - vertices[:, :1]
        valid = np.linalg.matrix_rank(edges) == size - 1
        radii = np.full(len(group), np.nan)
        if valid.any():
            e = edges[valid]
            rhs = np.square(e).sum(axis=2) / 2
            basis = e if e.shape[1] == e.shape[2] else np.linalg.qr(e.swapaxes(1, 2))[1].swapaxes(1, 2)
            center = np.linalg.solve(basis, rhs[:, :, None])[:, :, 0]
            radii[valid] = np.square(center).sum(axis=1)
        matches = np.isclose(radii, [filtration[s] for s in group], rtol=1e-9, atol=1e-12)
        for s, matches_own in zip(group, matches):
            if matches_own:
                active[s] = s
                continue
            parents = [p for p in cofaces[s] if np.isclose(filtration[p], filtration[s], rtol=1e-9, atol=1e-12)]
            if parents:
                active[s] = active[min(parents)]
            else:
                radius, _ = _rational_sphere(coords[list(s)])
                if not np.isclose(float(radius), filtration[s], rtol=1e-9, atol=1e-12):
                    raise RuntimeError("Active sphere disagrees with GUDHI")
                active[s] = s
                exact.add(s)
    return active, exact


def _sphere_values(points, sources):
    """Differentiable squared radii grouped by vertex count, then restored to source order."""
    batches, positions = [], []
    for size in range(1, points.shape[1] + 2):
        group = [i for i, s in enumerate(sources) if len(s) == size]
        if not group:
            continue
        vertices = points[[list(sources[i]) for i in group], :]
        edges = vertices[:, 1:] - vertices[:, :1]
        if size == 1:
            radius = vertices.sum(dim=(1, 2)) * 0
        elif size == 2:
            radius = edges.square().sum(dim=(1, 2)) / 4
        else:
            rhs = (edges.square().sum(dim=2) / 2).unsqueeze(-1)
            if edges.shape[1] == edges.shape[2]:
                center = torch.linalg.solve(edges, rhs)
            else:
                _, upper = torch.linalg.qr(edges.transpose(1, 2))
                center = torch.linalg.solve_triangular(upper.transpose(1, 2), rhs, upper=False)
            radius = center.square().sum(dim=(1, 2))
        batches.append(radius)
        positions.extend(group)
    return torch.cat(batches)[np.argsort(positions)]


def alpha_diagrams(points):
    """Finite H0/H1 bars. Differentiate their active spheres with GUDHI pairings fixed."""
    if points.ndim != 2 or not 1 <= points.shape[1] <= 3 or points.dtype != torch.float64:
        raise ValueError("Expected float64 points [n,d] with 1 <= d <= 3")
    coords = points.detach().cpu().numpy()
    if not np.isfinite(coords).all() or len(np.unique(coords, axis=0)) != len(coords):
        raise ValueError("Point coordinates must be finite and unique")
    empty = points.sum() * 0 + points.new_empty((0, 2))
    if not len(points):
        return empty, empty
    tree, pairs = _alpha_pairs(coords)
    filtration = {tuple(s): value for s, value in tree.get_filtration()}
    expected = np.array(list(filtration.values()))
    if not np.isfinite(expected).all():
        raise ArithmeticError("Nonfinite GUDHI filtration")
    active, exact = _active_spheres(coords, filtration)
    sources = list(set(active.values()))
    index = {s: i for i, s in enumerate(sources)}
    regular = [s for s in sources if s not in exact]
    regular_values = _sphere_values(points, regular) if regular else ()
    if exact:
        regular_by_source = dict(zip(regular, regular_values))
        values = torch.stack([_ExactRadius.apply(points[list(s)]) if s in exact else regular_by_source[s]
                              for s in sources])
    else:
        values = regular_values
    mapping = np.array([index[active[s]] for s in filtration])
    pair_indices = [np.array([[index[active[b]], index[active[d]]] for b, d in group], dtype=np.int64)
                    .reshape(-1, 2) for group in pairs]

    def mismatch():
        actual = values.detach().cpu().numpy()[mapping]
        return ~np.isclose(actual, expected, rtol=1e-8, atol=1e-11)

    def refine(indices):
        return torch.stack([_ExactRadius.apply(points[list(s)]) if i in indices else values[i]
                            for i, s in enumerate(sources)])

    # Re-evaluate rejected endpoints on their exact rational spheres.
    rejected = set(mapping[mismatch()])
    if rejected:
        values = refine(rejected)
        if mismatch().any():
            raise ArithmeticError("Exact sphere disagrees with GUDHI endpoints")

    # A true short bar can reverse under floating-point evaluation. Resolve both
    # spheres exactly and verify their order before rounding back to float64.
    rounded = values.detach().cpu().numpy()
    reversed_pairs = [(b, d) for group in pair_indices for b, d in group[rounded[group[:, 1]] < rounded[group[:, 0]]]]
    if reversed_pairs:
        affected = {i for pair in reversed_pairs for i in pair}
        radii = {i: _rational_sphere(coords[list(sources[i])])[0] for i in affected}
        if any(radii[d] < radii[b] for b, d in reversed_pairs):
            raise ArithmeticError("Exact active spheres violate persistence order")
        values = refine(affected)
        if mismatch().any():
            raise ArithmeticError("Exact ordered sphere disagrees with GUDHI")
    diagrams = tuple(values[group] if len(group) else empty for group in pair_indices)
    if any((d[:, 1] < d[:, 0]).any() for d in diagrams):
        raise ArithmeticError("Negative persistence")
    return diagrams


def paper_two_dimension_discrepancy(predicted, target):
    """Average H0/H1 loss using the five longest matched finite bars per dimension."""
    terms = []
    for p, t in zip(predicted, target):
        count = min(5, len(p), len(t))
        if count == 0:
            terms.append((p.sum() + t.sum()) * 0)
            continue
        pl, tl = p[:, 1] - p[:, 0], t[:, 1] - t[:, 0]
        pi = torch.argsort(pl, descending=True, stable=True)[:count]
        ti = torch.argsort(tl, descending=True, stable=True)[:count]
        terms.append(((p[pi] - t[ti]).square().sum(1) + (pl[pi] - tl[ti]).square()).mean())
    return sum(terms) / 2


def _lift_patch(probability, target):
    """Lift fixed foreground (x/h,y/h) by probability or eight-neighbor GT density."""
    rows, cols = (target > 0).nonzero(as_tuple=True)
    row, col = rows - rows.min(), cols - cols.min()
    xy = torch.stack([col.double(), row.double()], dim=1) / target.shape[0]
    kernel = target.new_ones((1, 1, 3, 3))
    kernel[0, 0, 1, 1] = 0
    neighbors = F.conv2d(target[None, None], kernel, padding=1)[0, 0]
    target_z = target[rows, cols] * (0.8 + 0.2 * neighbors[rows, cols] / 8)
    return (torch.cat([xy, probability[rows, cols, None]], dim=1),
            torch.cat([xy, target_z[:, None]], dim=1))


class LocalAlpha:
    def __init__(self):
        self.targets = {}

    def __call__(self, probability, target):
        """Mean patch loss on a 4×4 native grid, using patches with at least 20% foreground."""
        if probability.shape != target.shape or target.ndim != 4 or target.shape[1] != 1:
            raise ValueError("Probability and binary target must have shape [B,1,H,W]")
        target = target.detach().to("cpu", torch.float64)
        height, width = target.shape[-2:]
        if min(height, width) < 4 or not ((target == 0) | (target == 1)).all():
            raise ValueError("Expected binary targets large enough for a 4×4 grid")
        losses = []
        for p, y in zip(probability[:, 0], target[:, 0]):
            for i in range(4):
                for j in range(4):
                    rows = slice(i * height // 4, (i + 1) * height // 4)
                    cols = slice(j * width // 4, (j + 1) * width // 4)
                    patch = y[rows, cols]
                    if int(patch.sum()) / patch.numel() < 0.2:
                        continue
                    points, truth = _lift_patch(p[rows, cols].to("cpu", torch.float64), patch)
                    key = sha256(truth.numpy().tobytes()).digest()
                    if key not in self.targets:
                        self.targets[key] = fixed_target_diagrams(truth)
                    loss = paper_two_dimension_discrepancy(alpha_diagrams(points), self.targets[key])
                    losses.append(loss.to(probability.device))
        return torch.stack(losses).mean() if losses else probability.sum() * 0


def main():
    torch.manual_seed(17)
    images = torch.rand(4, 1, 300, 300)
    masks = torch.zeros_like(images)
    masks[:, :, 30:46, 0:75] = 1
    masks[:, :, 38, 75:240] = 1

    model = DCTU(nn.Conv2d(1, 1, kernel_size=3, padding=1))
    optimizer = torch.optim.Adam(model.student.parameters(), lr=1e-3, weight_decay=1e-8)
    loss = model.training_loss(images, masks, range(len(images)), epoch=31)
    loss.backward()
    optimizer.step()
    model.update_teacher()

    model.eval()
    with torch.no_grad():
        logits = model(images)
    assert logits.shape == masks.shape and torch.isfinite(logits).all()
    print(f"logits={tuple(logits.shape)}, loss={loss.item():.4f}")


if __name__ == "__main__":
    main()


# Soft skeletonization by Johannes C. Paetzold and Suprosanna Shit.
#
# https://github.com/jocpae/clDice
#
# MIT License
#
# Copyright (c) 2021 Johannes C. Paetzold and Suprosanna Shit
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
