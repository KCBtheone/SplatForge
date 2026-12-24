"""AmbiSuR ordered planar compositing on the existing CUDA tile lists."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

import torch
import torch.nn.functional as F


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load

    from ...._paths import output_path

    build = output_path(Path(os.environ["TORCH_EXTENSIONS_DIR"]) / "ambisur_raster")
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="sf_ambisur_raster",
        sources=[str(Path(__file__).with_suffix(".cu"))],
        build_directory=str(build),
        extra_cuda_cflags=["-O3", "--fmad=false"],
        verbose=False,
    )


class _PlanarComposite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, pixels, rays, offsets, indices, absolute, settings,
                selected_ids, selected_planes):
        image, prefix, crossing, observed = extension().forward(
            rows, pixels, rays, offsets, indices, *settings
        )
        ctx.save_for_backward(rows, pixels, rays, offsets, indices, image, prefix,
                              crossing, selected_ids)
        ctx.set_materialize_grads(False)
        ctx.absolute = absolute
        ctx.settings = settings
        # Isolating geometry changes only which parameters receive derivatives.
        # The two outputs share the same primal and have separate cotangents.
        ctx.mark_non_differentiable(observed)
        return image, image[..., 4:8] if selected_planes is not None else None, observed

    @staticmethod
    def backward(ctx, grad, plane_grad, _observed_grad):
        *saved, selected_ids = ctx.saved_tensors
        if grad is None:
            grad = torch.zeros_like(saved[5])
        values, absolute, *planes = extension().backward(
            *saved, grad.contiguous(), *ctx.settings,
            None if plane_grad is None else plane_grad.contiguous(),
        )
        if ctx.absolute is not None:
            ctx.absolute.add_(absolute)
        selected_grad = None
        if plane_grad is not None:
            selected_grad = planes[0] if selected_ids is None else planes[0].index_select(0, selected_ids)
        return values, None, None, None, None, None, None, None, selected_grad


def _plane_depth(nsum, dsum, alpha, rays):
    dot = (nsum * rays).sum(-1, keepdim=True)
    valid = (alpha > 1e-8) & (dot.abs() > 1e-8)
    return torch.where(valid, dsum / torch.where(valid, dot, 1), 0)


def render_planar(
    xy, conic, opacity, color, normal, distance, ray_color, selected,
    rays, intrinsics, offsets, indices, *, tile_size, near, far, extent, background,
    isolated=None, author=False,
):
    """Return the nine Studio channels. Ray consistency only differentiates color."""
    if rays.requires_grad or intrinsics.requires_grad:
        raise ValueError("AmbiSuR CUDA requires fixed camera rays and intrinsics")
    if xy.device.type != "cuda" or xy.dtype != torch.float32:
        raise ValueError("AmbiSuR CUDA requires CUDA float32 inputs")
    rows = torch.cat((
        xy, conic.flatten(1), opacity.reshape(-1, 1), color, normal,
        distance[:, None], ray_color, selected[:, None].to(xy.dtype),
    ), dim=1)
    pixels = (rays @ intrinsics.T)[..., :2].contiguous()
    ids, planes = (None, None) if isolated is None else isolated
    if author:
        # The footprint uses pixel centers, but the depth ray in the DTU
        # training code uses integer coordinates and a centered principal point.
        rays = rays.clone()
        rays[..., :2] -= .5 / intrinsics.diagonal()[:2]
    image, plane, observed = _PlanarComposite.apply(
        rows, pixels, rays.contiguous(), offsets, indices, getattr(xy, "absgrad", None),
        (tile_size, near, far, extent * extent, author), ids, planes,
    )
    rgb, alpha, nsum, dsum, mass, variance, median = image.split((3, 1, 3, 1, 1, 1, 1), -1)
    depth = _plane_depth(nsum, dsum, alpha, rays)
    unused = torch.zeros_like(alpha)
    if author:
        def plane_value(n, d):
            denom = (n * rays).sum(-1, keepdim=True) + 1e-8
            return d / torch.where(denom == 0, 1e-8, denom)
        extra = None if plane is None else plane_value(plane[..., :3], plane[..., 3:])
        return (
            rgb + (1 - alpha) * rgb.new_tensor(background), alpha, plane_value(nsum, dsum),
            F.normalize(nsum, dim=-1), unused, unused, median, variance, mass,
            nsum, -dsum, observed, extra,
        )
    maps = (
        rgb + (1 - alpha) * rgb.new_tensor(background), alpha, depth,
        F.normalize(nsum, dim=-1), unused, unused, median, variance, mass,
    )
    if plane is None:
        return maps
    return (*maps, _plane_depth(plane[..., :3], plane[..., 3:], alpha, rays))
