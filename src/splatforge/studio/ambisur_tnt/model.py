"""Gaussian parameters, adaptive point count and interoperable PLY files."""

import numpy as np
import torch
from torch import nn

from .render import DC_BASIS, rotation_matrices


def initialize_model(points, colors, device):
    from scipy.spatial import cKDTree

    if len(points) < 4 or points.shape != colors.shape or not np.isfinite(points).all():
        raise ValueError("The seed must contain at least four finite colored points.")
    distances, _ = cKDTree(points).query(points, k=4, workers=4)
    log_radius = np.log(np.maximum(np.mean(distances[:, 1:] ** 2, axis=1), 1e-7)) / 2
    means = torch.from_numpy(np.asarray(points, dtype=np.float32)).to(device)
    dc = (torch.as_tensor(colors, dtype=torch.float32, device=device) - 0.5) / DC_BASIS
    quaternion = means.new_zeros((len(points), 4))
    quaternion[:, 0] = 1
    return nn.ParameterDict({
        "means": means,
        "dc": dc[:, None].contiguous(),
        "rest": means.new_zeros((len(points), 15, 3)),
        "log_scale": torch.as_tensor(log_radius, dtype=torch.float32, device=device)[:, None].repeat(1, 3),
        "quat": quaternion,
        "opacity": torch.logit(means.new_full((len(points), 1), 0.1)),
    })


def _ply_fields():
    return {
        "means": ("x", "y", "z"),
        "dc": tuple(f"f_dc_{i}" for i in range(3)),
        "rest": tuple(f"f_rest_{i}" for i in range(45)),
        "opacity": ("opacity",),
        "log_scale": tuple(f"scale_{i}" for i in range(3)),
        "quat": tuple(f"rot_{i}" for i in range(4)),
    }


def read_ply(path, device):
    from plyfile import PlyData

    vertex = PlyData.read(path)["vertex"]
    params = {}
    for name, fields in _ply_fields().items():
        array = np.stack([vertex[field] for field in fields], axis=1).astype(np.float32)
        value = torch.from_numpy(array).to(device)
        if name in ("dc", "rest"):
            value = value.reshape(len(vertex), 3, -1).transpose(1, 2).contiguous()
        params[name] = value
    return params


def write_ply(path, params):
    from plyfile import PlyData, PlyElement

    fields = _ply_fields()
    columns = (*fields["means"], "nx", "ny", "nz",
               *(field for key, group in fields.items() if key != "means" for field in group))
    vertex = np.zeros(len(params["means"]), dtype=[(name, "<f4") for name in columns])
    for name, names in fields.items():
        value = params[name].detach()
        if name in ("dc", "rest"):
            value = value.transpose(1, 2)
        data = value.reshape(len(value), len(names)).cpu().numpy()
        for offset, field in enumerate(names):
            vertex[field] = data[:, offset]
    PlyData([PlyElement.describe(vertex, "vertex")]).write(path)


def make_optimizer(params, recipe, extent, fused):
    rates = {
        "means": extent * recipe.position_lr_start,
        "dc": recipe.sh_lr,
        "rest": recipe.sh_lr / 20,
        "opacity": recipe.opacity_lr,
        "log_scale": recipe.scale_lr,
        "quat": recipe.rotation_lr,
    }
    groups = [{"params": [params[name]], "lr": lr, "name": name} for name, lr in rates.items()]
    return torch.optim.Adam(groups, eps=1e-15, fused=fused)


def _rebind(params, optimizer, name, new_data, moment_transform):
    previous = params[name]
    replacement = nn.Parameter(new_data)
    group = next(group for group in optimizer.param_groups if group["name"] == name)
    state = optimizer.state.pop(previous, {})
    if state:
        for key in ("exp_avg", "exp_avg_sq"):
            state[key] = moment_transform(state[key])
        optimizer.state[replacement] = state
    group["params"] = [replacement]
    params[name] = replacement


@torch.no_grad()
def _replace_rows(params, optimizer, parents, new, changed_means=None, scale_reduction=None):
    memory = len(new)
    for name, old in params.items():
        extra = old[new]
        if name == "means" and changed_means is not None:
            extra = changed_means
        elif name == "log_scale" and scale_reduction is not None:
            extra = extra - scale_reduction
        values = torch.cat((old[parents], extra), dim=0)
        _rebind(params, optimizer, name, values,
                lambda moment: torch.cat((moment[parents], moment.new_zeros((memory, *moment.shape[1:])))))


@torch.no_grad()
def reset_opacity(params, optimizer):
    values = torch.logit(params["opacity"].sigmoid().clamp_max(0.01).clamp_min(1e-10))
    _rebind(params, optimizer, "opacity", values, torch.zeros_like)


@torch.no_grad()
def add_observation(stats, output, view):
    visible = output.radii > 0
    observed = output.observed > 0
    stats[:, 3] = torch.where(observed, torch.maximum(stats[:, 3], output.radii), stats[:, 3])
    ndc_factor = stats.new_tensor([view.width / 2, view.height / 2])
    if output.centers.grad is not None and output.absolute.grad is not None:
        stats[:, 0] += (output.centers.grad * ndc_factor).norm(dim=1) * visible
        stats[:, 1] += (output.absolute.grad * ndc_factor).norm(dim=1) * visible
    stats[:, 2] += visible


def _cap(eligible, values, limit):
    if limit <= 0:
        return torch.zeros_like(eligible)
    if int(eligible.sum()) <= limit:
        return eligible
    cutoff = torch.quantile(torch.where(eligible, values, 0.0), 1 - limit / len(eligible))
    return eligible & (values > cutoff)


@torch.no_grad()
def densify(params, optimizer, stats, recipe, extent, iteration):
    means = params["means"]
    count = len(means)
    scales = params["log_scale"].exp()
    large = scales.amax(1) > extent * recipe.dense_fraction
    signed, absolute = (stats[:, :2] / stats[:, 2:3].clamp_min(1)).unbind(1)
    limit = recipe.max_points - count
    clone = _cap((signed >= recipe.grad_threshold) & ~large, signed, limit)
    clone_ids = torch.where(clone)[0]
    remaining = limit - len(clone_ids)
    strong = (signed >= recipe.grad_threshold) & large
    primary = _cap(strong, signed, remaining)
    secondary = (absolute >= recipe.abs_grad_threshold) & large & ~primary
    secondary &= stats[:, 3] > recipe.min_abs_split_radius
    if int(strong.sum()) <= remaining:
        secondary = _cap(secondary, absolute, min(recipe.max_abs_splits, remaining - int(primary.sum())))
    else:
        secondary = torch.zeros_like(secondary)
    split = primary | secondary
    split_ids = torch.where(split)[0].repeat(2)
    new = torch.cat((clone_ids, split_ids))
    offsets = torch.normal(torch.zeros_like(scales[new]), scales[new])
    rotations = rotation_matrices(params["quat"][new])
    displaced = means[new] + (rotations @ offsets[:, :, None]).squeeze(-1)
    reduction = means.new_zeros((len(new), 1))
    reduction[len(clone_ids):] = np.log(1.6)
    keep = params["opacity"].sigmoid().flatten() >= recipe.opacity_cull
    keep_new = keep[new].clone()
    if iteration > recipe.opacity_reset:
        keep &= scales.amax(1) <= 0.1 * extent
        keep_new &= (scales[new] * (-reduction).exp()).amax(1) <= 0.1 * extent
    if not bool((keep & ~split).any() | keep_new.any()):
        raise RuntimeError("Densification removed all Gaussians.")
    _replace_rows(params, optimizer, keep & ~split, new[keep_new], displaced[keep_new], reduction[keep_new])
    return stats.new_zeros((len(params["means"]), 4))


@torch.no_grad()
def trim(params, optimizer, stats, keep):
    if not keep.any():
        raise RuntimeError("Multi-view trimming removed all Gaussians.")
    _replace_rows(params, optimizer, keep, torch.empty(0, dtype=torch.long, device=keep.device))
    return stats[keep]
