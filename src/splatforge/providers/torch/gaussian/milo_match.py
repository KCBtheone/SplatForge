"""Optional RaDe-GS training pairs for MILo. Both views use Studio pixel centers."""

from dataclasses import replace
from functools import lru_cache
import math
import os
from pathlib import Path
import random

import torch

from . import milo_splat
from .reference import pixel_rays


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load
    from ...._paths import output_path

    directory = output_path(Path(os.environ["TORCH_EXTENSIONS_DIR"]) / "milo_match")
    directory.mkdir(exist_ok=True, parents=True)
    return load(name="sf_milo_match", sources=[str(Path(__file__).with_suffix(".cu"))],
                build_directory=str(directory), extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3", "--fmad=false"])


def camera_pairs(cameras, indices):
    """Use the eight closest training cameras within the allowed baseline and angle."""
    if not cameras or len(cameras) != len(indices):
        raise ValueError("MILo DTU requires a camera per training view")
    poses = torch.stack([camera.camera_to_world for camera in cameras]).cpu()
    centers = poses[:, :3, 3]
    look = torch.nn.functional.normalize(poses[:, :3, 2], dim=-1)
    distance = (centers[:, None] - centers[None]).norm(dim=-1)
    compatible = ((distance > .01) & (distance < 1.5)
                  & ((look @ look.T) > math.cos(math.pi / 6)))
    pairs = {}
    for i, key in enumerate(indices):
        order = distance[i].argsort(stable=True)
        pairs[key] = [indices[j] for j in order[compatible[i, order]][:8].tolist()]
        if not pairs[key]:
            raise ValueError(f"No admissible training partner for DTU view {key}")
    return pairs


class _Range(torch.autograd.Function):
    """Query the continuous neighbor ray at the projected reference point."""

    @staticmethod
    def forward(ctx, rows, xy, offsets, ids, width, height):
        value, tail, end = extension().ranges(rows, xy, offsets, ids, width, height)
        ctx.save_for_backward(rows, xy, ids, offsets, value, tail, end)
        ctx.shape = width, height
        return value

    @staticmethod
    def backward(ctx, grad):
        rows, xy, ids, offsets, value, tail, end = ctx.saved_tensors
        dr, du = extension().range_vjp(rows, xy, offsets, ids, *ctx.shape,
                                        value, tail, end, grad.contiguous())
        return dr, du, None, None, None, None


class _Correlation(torch.autograd.Function):
    """Only the tangent plane depends on the model in this fixed camera pair."""

    @staticmethod
    def forward(ctx, ratios, indices, a, b, relative, k, other):
        costs, derivatives = extension().patches(
            ratios.contiguous(), indices.contiguous(), a.contiguous(), b.contiguous(),
            relative.contiguous(), k.contiguous(), other.contiguous())
        ctx.save_for_backward(derivatives)
        return costs

    @staticmethod
    def backward(ctx, grad):
        derivatives, = ctx.saved_tensors
        return derivatives * grad[:, None], None, None, None, None, None, None


def neighbor_ranges(scene, camera, cfg, uv):
    # A peak opacity of 1 reaches 1/255 at sqrt(2 log(255)) standard deviations.
    active = replace(cfg, sigma_extent=math.sqrt(2 * math.log(255.)))
    rows, _, bounds = milo_splat.projection(scene, camera, active, color=False)
    offsets, ids = milo_splat.tile_members_cuda(
        bounds, width=camera.width, height=camera.height, tile_size=8,
        near=cfg.near, far=cfg.far)
    return _Range.apply(rows.contiguous(), uv.contiguous(), offsets.int(), ids.int(),
                        camera.width, camera.height)


def _gray(image):
    return image @ image.new_tensor((.299, .587, .114))


def paired_losses(pipeline, sample, output, *, query=None):
    settings = pipeline.config.loss
    index = random.choice(pipeline.pairs[sample["index"]])
    neighbor = pipeline.data.sample(index, pipeline.model.device)
    a, b = sample["camera"], neighbor["camera"]
    relative = b.world_to_camera @ a.camera_to_world
    r, t = relative[:3, :3], relative[:3, 3]
    n = a.height * a.width
    rays = pixel_rays(a.K, width=a.width, height=a.height).reshape(n, 3)
    points = output.depth.reshape(n, 1) * rays
    neighbor_points = points @ r.T + t
    project = neighbor_points[:, :2] / neighbor_points[:, 2:].clamp_min(1.e-6)
    uv = project * b.K.diagonal()[:2] + b.K[:2, 2]
    if query is None:
        length = neighbor_ranges(pipeline._filtered_scene(), b, pipeline.config.render, uv)
    else:
        length = query(b, uv)
    direction = torch.nn.functional.normalize(neighbor_points, dim=-1)
    returned = (length[:, None] * direction - t) @ r
    delta = returned[:, :2] / returned[:, 2:].clamp_min(1.e-6) - rays[:, :2]
    shift = torch.linalg.vector_norm(delta * a.K.diagonal()[:2], dim=-1)
    normals = output.normals.reshape(n, 3)
    distance = -(normals * points).sum(dim=-1)
    with torch.no_grad():
        valid = ((points[:, 2] > 0) & (neighbor_points[:, 2] > 0) & (returned[:, 2] > 0)
                 & (length > 0) & (shift < settings.multiview_pixel_threshold))
        indices = (valid & (distance > 1.e-6)).nonzero(as_tuple=True)[0]
        weight = torch.exp(-shift)
    geo = torch.where(valid, weight * shift, 0.).sum() / valid.sum().clamp_min(1)
    cost = _Correlation.apply(normals[indices] / distance[indices, None], indices,
                              _gray(sample["image"]), _gray(neighbor["image"]),
                              relative, a.K, b.K)
    mask = cost < .9
    ncc = torch.where(mask, weight[indices] * cost, 0.).sum() / mask.sum().clamp_min(1)
    # Restore the pixel-sum convention of the other MILo image losses.
    return {"pair_geometry": geo * (n * settings.multiview_geometry),
            "pair_photo": ncc * (n * settings.multiview_photometric)}
