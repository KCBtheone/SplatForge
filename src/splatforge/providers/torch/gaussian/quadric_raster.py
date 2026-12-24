"""Tile sorting and differentiable rasterization of signed quadratic patches."""

import numpy as np
import torch
from torch.nn import functional as F

from ....studio.native_kernels import _launch
from ....studio.renderers import RenderOutput
from .reference import sh_color


@torch.no_grad()
def _patch_bins(rows, k, lower, upper, visible, width, height, max_cost):
    cols, grid_rows = (width + 15) // 16, (height + 15) // 16
    if not torch.isfinite(lower).all() or not torch.isfinite(upper).all():
        raise FloatingPointError("nonfinite QGS support bounds")
    extent = lower.new_tensor((cols, grid_rows))
    lo = (lower / 16).floor().clamp_min(0).minimum(extent)
    hi = (upper / 16).ceil().clamp_min(0).minimum(extent)
    rect = torch.cat((lo, hi), dim=-1).int()
    counts = torch.where(visible, (hi-lo).clamp_min(0).prod(-1), 0).long()
    ends = counts.cumsum(0)
    total = int(ends[-1]) if len(ends) else 0
    if total >= 2**31:
        raise ValueError("QGS tile list exceeds int32")
    keys = ends.new_empty(total)
    ids = rect.new_empty(total)
    if total:
        _launch("patch_keys", len(rows), rows, rows, k, torch.cat((lower, upper), 1),
                rect, ends.int(), np.int32(len(rows)), np.int32(cols), max_cost, keys, ids,
                templated=False)
        keys, order = torch.sort(keys, stable=True)
        ids = ids[order]
    start_keys = torch.arange(cols * grid_rows + 1, device=rows.device, dtype=torch.int64) << 32
    return torch.searchsorted(keys, start_keys, out_int32=True), ids


class _Patches(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, k, offsets, ids, width, height, max_cost):
        pixels = rows.new_empty((height, width, 12))
        median_scan = offsets.new_empty((height, width))
        ctx.dims = np.int32(width), np.int32(height), max_cost
        ctx.threads = 256 * (offsets.numel() - 1)
        _launch("patch_pixels<false>", ctx.threads, rows, rows, k, offsets, ids, *ctx.dims,
                pixels, median_scan, np.uint64(0), np.uint64(0), templated=False)
        ctx.save_for_backward(rows, k, offsets, ids, pixels, median_scan)
        return pixels

    @staticmethod
    def backward(ctx, upstream):
        rows, k, offsets, ids, pixels, median_scan = ctx.saved_tensors
        grad = torch.zeros_like(rows)
        _launch("patch_pixels<true>", ctx.threads, rows, rows, k, offsets, ids, *ctx.dims,
                pixels, median_scan, upstream.contiguous(), grad, templated=False)
        return grad, None, None, None, None, None, None


def render_patches(scene, camera, cfg, origin, center, basis, lower, upper, visible, screen, radii):
    if not center.is_cuda or center.dtype != torch.float32 or camera.K.dtype != torch.float32:
        raise ValueError("fused QGS requires CUDA float32")
    k = camera.K.contiguous()
    w, h = camera.width, camera.height
    color = sh_color(scene.sh, scene.means - camera.origin.to(center), degree=scene.sh_degree)
    scales = scene.signed_scales
    safe = scales.abs().clamp_min(1.e-8).copysign(scales)
    # Reciprocal axes are cached for intersection, with the scale adjoints
    # accumulated directly into the signed axis fields by the reverse pass.
    with torch.no_grad():
        xy = safe[:, :2]
        inverse = xy.square().reciprocal().copysign(xy)
    rows = torch.cat((origin, basis.flatten(1), safe, scene.opacities[:, None], color,
                      center[:, 2:].detach(), inverse, safe[:, 2:].detach().reciprocal()), 1).contiguous()
    if rows.shape[1] != 23 or rows.dtype != torch.float32:
        raise ValueError("invalid QGS patch fields")
    max_cost = np.float32(cfg.sigma_extent**2)
    offsets, ids = _patch_bins(rows, k, lower, upper, visible, w, h, max_cost)
    pixels = _Patches.apply(rows, k, offsets, ids, w, h, max_cost)
    rgb, alpha, total, nsum, median, dist, curvature, _ = pixels.split((3, 1, 1, 3, 1, 1, 1, 1), -1)
    rgb = rgb + (1 - alpha) * center.new_tensor(cfg.background)
    depth = (total / alpha.clamp_min(1.e-8)).lerp(median, cfg.depth_ratio)
    out = RenderOutput(rgb, alpha, depth, F.normalize(nsum, dim=-1), None, dist, median,
                       rgb, alpha * 0, screen, torch.where(visible, radii, 0.), nsum, "l2")
    out.surface_curvature = curvature.detach()
    return out
