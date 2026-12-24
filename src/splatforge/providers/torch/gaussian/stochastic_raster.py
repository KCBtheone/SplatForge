"""Tiled conditional Gaussian rendering and continuous cross-view sampling."""

import numpy as np
import torch
from torch.nn import functional as F

from ....studio.native_kernels import _launch
from ....studio.renderers import RenderOutput
from .reference import rotation_matrix, sh_color


@torch.no_grad()
def _bins(rows, lower, upper, visible, width, height, *, clip_ellipse=False):
    cols, lines = (width + 15) // 16, (height + 15) // 16
    rect = torch.cat((lower, upper), dim=1).int()
    sizes = torch.where(visible, (upper-lower).clamp_min(0).prod(-1), 0).long()
    end = sizes.cumsum(0)
    total = int(end[-1]) if len(end) else 0
    if total >= 2**31:
        raise ValueError("GGGS tile list exceeds int32")
    keys, ids = end.new_empty(total), rect.new_empty(total)
    if total:
        _launch("stochastic_keys", len(rows), rows, rows, rect, end.int(),
                np.int32(len(rows)), np.int32(cols), keys, ids, templated=False)
        if clip_ellipse:
            _launch("scaffold_clip_tiles", total, rows, rows, np.int32(cols), np.int32(total), keys, ids,
                    templated=False)
        keys, order = torch.sort(keys, stable=True)
        ids = ids[order]
    boundaries = torch.arange(lines*cols+1, device=rows.device, dtype=torch.int64) << 32
    return torch.searchsorted(keys, boundaries, out_int32=True), ids


def _fields(parameters, scene, camera, query):
    uv, widths, slopes, radius, precision, normals = parameters
    if not uv.is_cuda or uv.dtype != torch.float32 or camera.K.dtype != uv.dtype:
        raise ValueError("fused GGGS requires CUDA float32 inputs")
    color = (torch.zeros_like(normals) if query else
             sh_color(scene.sh, scene.means - camera.origin.to(uv), degree=scene.sh_degree))
    fields = torch.cat((uv, widths, slopes, radius[:, None], precision.sqrt()[:, None],
                        scene.opacities[:, None], color, normals), dim=-1).contiguous()
    if fields.shape != (len(uv), 16) or fields.dtype != torch.float32:
        raise ValueError("invalid GGGS conditional fields")
    return fields


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, center, q, widths, rotation, limit, near):
        if any(not t.is_cuda or t.dtype != torch.float32 for t in (center, q, widths, rotation, limit)):
            raise ValueError("GGGS projection needs CUDA float32")
        if (center.shape != (len(center), 3) or q.shape != (len(center), 4) or widths.shape != center.shape
                or rotation.shape != (3, 3) or limit.shape != (2,)):
            raise ValueError("unexpected GGGS projection layout")
        if rotation.requires_grad or limit.requires_grad:
            raise ValueError("GGGS fused projection requires fixed calibration")
        ctx.dimensions = np.float32(near), np.int32(len(center))
        ctx.save_for_backward(center, q, widths, rotation, limit)
        out = center.new_empty((len(center), 12))
        _launch("stochastic_project<false>", len(center), center, center, q, widths, rotation, limit,
                *ctx.dimensions, out, *([np.uint64(0)]*4), templated=False)
        return out

    @staticmethod
    def backward(ctx, grad):
        center, q, widths, rotation, limit = ctx.saved_tensors
        dc, dq, ds = (torch.empty_like(t) for t in (center, q, widths))
        _launch("stochastic_project<true>", len(center), center, center, q, widths, rotation, limit,
                *ctx.dimensions, np.uint64(0), grad.contiguous(), dc, dq, ds, templated=False)
        return dc, dq, ds, None, None, None


def project_stochastic(center, quats, widths, rotation, limit, near):
    result = _Projection.apply(center.contiguous(), F.normalize(quats, dim=-1).contiguous(),
                               widths.contiguous(), rotation.contiguous(), limit.contiguous(), near)
    uv, footprint, slopes, radius, precision, normals = result.split((2, 3, 2, 1, 1, 3), 1)
    return uv, footprint, slopes, radius[:, 0], precision[:, 0], normals


class _Integrate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, rays, tiles, offsets, ids, k, width, height, votes, geometric, near, far):
        query = votes is None
        ctx.query, ctx.votes = query, votes
        ctx.dimensions = np.int32(width), np.int32(height)
        n = len(rays)
        ctx.bounds = np.int32(n), np.float32(near), np.float32(near*far/(far-near))
        null = np.uint64(0)
        counts = tiles.new_empty(n)
        prefix = (n, rows, rows, offsets, ids, rays, tiles, *ctx.bounds)
        which = "true" if query else "false"
        _launch(f"stochastic_hits<false, {which}>", *prefix, counts, null, null, null, templated=False)
        ends = counts.cumsum(0)
        size = int(ends[-1]) if n else 0
        if size >= 2**31:
            raise ValueError("GGGS ray list exceeds int32")
        ends = ends.int()
        hits = rows.new_empty((size, 4))
        out = rows.new_empty((n, 11))
        _launch(f"stochastic_hits<true, {which}>", *prefix, null, ends, hits, out, templated=False)
        if geometric:
            _launch("stochastic_root", n, rows, hits, ends, np.int32(n), out, templated=False)
        ctx.save_for_backward(rows, rays, ends, hits, out, k)
        return out

    @staticmethod
    def backward(ctx, upstream):
        rows, rays, ends, hits, out, k = ctx.saved_tensors
        dfields = torch.zeros_like(rows)
        query = ctx.query
        drays = torch.empty_like(rays) if query else None
        which = "true" if query else "false"
        _launch(f"stochastic_adjoint<{which}>", len(rays), rows, rows, rays, ends, hits,
                out, upstream.contiguous(), *ctx.bounds, k, *ctx.dimensions,
                dfields, drays if query else np.uint64(0), np.uint64(0) if query else ctx.votes,
                templated=False)
        return (dfields, drays) + (None,) * 10


def render_stochastic(scene, camera, cfg, parameters, lower, upper, visible, screen, radii, geometric):
    w, h = camera.width, camera.height
    k = camera.K.contiguous()
    rows = _fields(parameters, scene, camera, False)
    offsets, ids = _bins(rows, lower, upper, visible, w, h)
    cols, lines = (w+15)//16, (h+15)//16
    # Keep entire warps in the same cell, including on the padded border.
    i = torch.arange(256*cols*lines, dtype=torch.int32, device=rows.device)
    tile = i // 256
    px = (tile % cols)*16 + (i % 16)
    py = (tile // cols)*16 + ((i // 16) % 16)
    rays = torch.stack(((px + .5 - k[0, 2])/k[0, 0], (py + .5 - k[1, 2])/k[1, 1]), 1)
    votes = rows.new_zeros((len(rows), 3))
    screen.gof_statistics = votes
    values = _Integrate.apply(rows, rays, tile, offsets, ids, k, w, h, votes, geometric, cfg.near, cfg.far)
    inverse_length = torch.rsqrt(1. + rays.square().sum(1, keepdim=True))
    maps = torch.cat((values[:, :9], values[:, 9:10]*inverse_length), 1)
    maps = maps.view(lines, cols, 16, 16, 10).transpose(1, 2).reshape(lines*16, cols*16, 10)[:h, :w]
    rgb, mass, nsum, m1, m2, depth = maps.split((3, 1, 3, 1, 1, 1), dim=2)
    rgb = rgb + (1-mass)*rows.new_tensor(cfg.background)
    dist = (mass*m2-m1.square()).clamp_min(0.)
    return RenderOutput(rgb, mass, depth, nsum/mass.clamp_min(1.e-8), None, dist, depth, rgb,
                        mass*0., screen, torch.where(visible, radii, 0.), nsum, "l2")


def query_stochastic(scene, camera, points, *, fused_projection=False):
    """Keep the gradients of both the subpixel query and the target splats."""
    from ....studio.methods.surface_rays import conditional_gaussians, gggs_tile_bounds

    w, h = camera.width, camera.height
    k = camera.K.contiguous()
    focal = k.diag()[:2]
    center_xy = focal.new_tensor([(w-1)*.5, (h-1)*.5])
    view = camera.world_to_camera
    center = scene.means @ view[:3, :3].T + view[:3, 3]
    widths = scene.scales.clamp_min(1.e-8)
    limit = .65*focal.new_tensor([w, h])/focal
    if fused_projection:
        params = project_stochastic(center, scene.quats, widths, view[:3, :3], limit, .2)
    else:
        basis = view[:3, :3] @ rotation_matrix(scene.quats)
        params = conditional_gaussians(center, basis, widths, .2, training_adjoint=True, view_limit=limit)
    rows = _fields(params, scene, camera, True)
    _, lower, upper = gggs_tile_bounds(params[0]*focal+center_xy, params[1], focal, w, h)
    visible = (center[:, 2] > .2) & (upper > lower).all(-1)
    offsets, ids = _bins(rows, lower, upper, visible, w, h)
    target = points.reshape(-1, 3)
    uv = target[:, :2] / target[:, 2:].clamp_min(.2)
    with torch.no_grad():
        pixel = uv*focal + center_xy
        valid = (target[:, 2] > .2) & ((pixel >= 0.) & (pixel <= 2.*center_xy)).all(-1)
        original = valid.nonzero().flatten()
        cells = ((pixel[original]+.5)/16).int()
        tiles, order = torch.sort(cells[:, 0]+((w+15)//16)*cells[:, 1])
        index = original[order]
    rays = uv[index].contiguous()
    result = _Integrate.apply(rows, rays, tiles, offsets, ids, k, w, h, None, True, .2, 100.)
    direction = F.normalize(F.pad(rays, (0, 1), value=1.), dim=-1)
    out = torch.zeros_like(target).index_copy(0, index, direction * result[:, 9:10])
    return out.reshape_as(points), (out[:, 2] > 0).reshape(points.shape[:-1])
