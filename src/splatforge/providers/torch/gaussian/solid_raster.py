"""Hierarchy-aware CUDA evaluation of Gaussian solid fields."""

import numpy as np
import torch
from torch.nn import functional as F

from ....studio.native_kernels import _launch
from ....studio.renderers import RenderOutput
from .reference import sh_color


@torch.no_grad()
def _order(rows, k, lower, upper, visible, width, height):
    columns, grid_rows = (width+15)//16, (height+15)//16
    if not torch.isfinite(lower).all() or not torch.isfinite(upper).all():
        raise FloatingPointError("nonfinite SOF tile bounds")
    rect = torch.cat((lower, upper), -1).int()
    counts = torch.where(visible, (upper-lower).clamp_min(0).prod(-1), 0).long()
    ends = counts.cumsum(0)
    total = int(ends[-1]) if len(ends) else 0
    if total >= 2**25:
        raise ValueError("SOF subtile lists exceed the int32 index range")
    keys = ends.new_empty(total)
    ids = rect.new_empty(total)
    if total:
        _launch("solid_keys", len(rows), rows, rows, k, rect, ends.int(),
                np.int32(len(rows)), np.int32(columns), keys, ids, templated=False)
        keys, order = torch.sort(keys, stable=True)
        ids = ids[order]
    tiles = columns*grid_rows
    starts = torch.arange(tiles + 1, device=rows.device, dtype=torch.int64) << 32
    offsets = torch.searchsorted(keys, starts, out_int32=True)
    coarse, fine = ids.new_empty(total*16), ids.new_empty(total*64)
    if total:
        _launch("solid_refine<4>", tiles*512, rows, rows, k, offsets, ids,
                np.int32(columns), coarse, templated=False)
        _launch("solid_refine<2>", tiles*256, rows, rows, k, offsets, coarse,
                np.int32(columns), fine, templated=False)
    return offsets, fine


class _Solids(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, k, offsets, ids, votes, width, height, near, far):
        maps = rows.new_empty((height, width, 11))
        selected = offsets.new_empty((height, width))
        ctx.threads = 256*(len(offsets)-1)
        ctx.dims = np.int32(width), np.int32(height), np.float32(near), np.float32(near*far/(far-near))
        for stage in (0, 1):
            _launch(f"solid_pixels<{stage}>", ctx.threads, rows, rows, k, offsets, ids,
                    *ctx.dims, maps, selected, np.uint64(0), np.uint64(0), np.uint64(0),
                    templated=False)
        ctx.save_for_backward(rows, k, offsets, ids, maps, selected)
        ctx.votes = votes
        return maps

    @staticmethod
    def backward(ctx, upstream):
        rows, k, offsets, ids, maps, selected = ctx.saved_tensors
        grad = torch.zeros_like(rows)
        _launch("solid_pixels<2>", ctx.threads, rows, rows, k, offsets, ids,
                *ctx.dims, maps, selected, upstream.contiguous(), grad, ctx.votes,
                templated=False)
        return grad, None, None, None, None, None, None, None, None


def render_solids(scene, camera, cfg, matrix, linear, constant, lower, upper, visible,
                  screen, radii, covariance):
    if not matrix.is_cuda or matrix.dtype != torch.float32 or camera.K.dtype != matrix.dtype:
        raise ValueError("fused SOF requires CUDA float32")
    k = camera.K.contiguous()
    w, h = camera.width, camera.height
    color = sh_color(scene.sh, scene.means - camera.origin.to(matrix), degree=scene.sh_degree)
    # Store only the six independent entries of the symmetric ray form.
    packed = torch.cat((matrix[:, 0], matrix[:, 1, 1:], matrix[:, 2, 2:]), 1)
    with torch.no_grad():
        xx, xy, yy = covariance[:, 0, 0], covariance[:, 0, 1], covariance[:, 1, 1]
        det = (xx*yy-xy.square()).clamp_min(1.e-20)
        shape = torch.stack((xx, xy, yy, yy/det, -xy/det, xx/det), -1)
    rows = torch.cat((packed, linear, constant[:, None], scene.opacities[:, None],
                      color, screen.detach()-.5, shape), -1).contiguous()
    if rows.shape[1] != 22 or rows.dtype != torch.float32:
        raise ValueError("invalid SOF fields")
    offsets, ids = _order(rows, k, lower, upper, visible, w, h)
    votes = rows.new_zeros((len(rows), 3))
    screen.gof_statistics = votes
    pixels = _Solids.apply(rows, k, offsets, ids, votes, w, h, cfg.near, cfg.far)
    rgb, mass, nsum, z, dist, _, occupancy = pixels.split((3, 1, 3, 1, 1, 1, 1), -1)
    rgb = rgb + (1 - mass)*matrix.new_tensor(cfg.background)
    return RenderOutput(rgb, occupancy, z, F.normalize(nsum, dim=-1), None, dist, z, rgb,
                        occupancy*0., screen, torch.where(visible, radii, 0.), nsum, "l2")
