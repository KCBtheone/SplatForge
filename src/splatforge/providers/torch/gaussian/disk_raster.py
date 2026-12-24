"""Perspective tangent-disk evaluation and differentiation over GPU tile lists."""

import numpy as np
import torch
from torch.nn import functional as F

from ....studio.native_kernels import _launch
from ....studio.renderers import RenderOutput
from .reference import sh_color
from .tile_binning_cuda import tile_members_cuda


class _Disks(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, k, offsets, ids, w, h, near, far):
        image = rows.new_empty((h, w, 10))
        moments = rows.new_empty((h, w, 3))
        stop = offsets.new_empty((h, w, 2))
        ctx.dims = np.int32(w), np.int32(h), np.float32(near), np.float32(near*far/(far-near))
        ctx.threads = 256 * (offsets.numel() - 1)
        _launch("disk_forward", ctx.threads, rows, rows, k, offsets, ids, *ctx.dims,
                image, moments, stop, templated=False)
        ctx.save_for_backward(rows, k, offsets, ids, image, moments, stop)
        return image

    @staticmethod
    def backward(ctx, upstream):
        rows, k, offsets, ids, image, moments, stop = ctx.saved_tensors
        gradient = torch.zeros_like(rows)
        _launch("disk_backward", ctx.threads, rows, rows, k, offsets, ids, *ctx.dims,
                image, moments, stop, upstream.contiguous(), gradient, templated=False)
        return gradient, None, None, None, None, None, None, None


def render_disks(scene, camera, cfg, center, basis, scales, footprint, radii, visible, screen):
    if center.dtype != torch.float32 or not center.is_cuda or camera.K.dtype != center.dtype:
        raise ValueError("fused disk evaluation requires CUDA float32")
    w, h = camera.width, camera.height
    with torch.no_grad():
        inside = ((footprint + radii[:, None] >= 0).all(1)
                  & (footprint - radii[:, None] <= center.new_tensor([w, h])).all(1))
        visible = visible & inside
        bounds = torch.cat((footprint, radii[:, None], torch.where(visible, center[:, 2], 0.)[:, None]), 1)
        offsets, ids = tile_members_cuda(bounds, width=w, height=h, tile_size=16, near=cfg.near, far=1.e30)

    tangents = basis[:, :, :2] * scales[:, None, :2]
    normal = F.normalize(basis[:, :, 2], dim=-1)
    normal = torch.where((center*normal).sum(1, keepdim=True) > 0, -normal, normal)
    color = sh_color(scene.sh, scene.means - camera.origin.to(scene.means), degree=scene.sh_degree)
    # Each row contains two tangent vectors, the center, filter center, normal, RGB and opacity.
    rows = torch.cat((tangents[:, :, 0], tangents[:, :, 1], center, footprint, normal,
                      color, scene.opacities[:, None]), 1).contiguous()
    if rows.dtype != torch.float32 or rows.shape[1] != 18:
        raise ValueError("invalid packed CUDA disk fields")
    image = _Disks.apply(rows, camera.K.contiguous(), offsets.int().contiguous(), ids.int().contiguous(),
                         w, h, cfg.near, cfg.far)
    rgb, mass, total, nsum, median, distortion = image.split((3, 1, 1, 3, 1, 1), -1)
    rgb = rgb + (1 - mass) * rows.new_tensor(cfg.background)
    depth = (total / mass.clamp_min(1e-8)).lerp(median, cfg.depth_ratio)
    return RenderOutput(rgb, mass, depth, F.normalize(nsum, dim=-1), None, distortion, median,
                        rgb, mass * 0, screen, torch.where(visible, radii, 0.), nsum, "l2")
