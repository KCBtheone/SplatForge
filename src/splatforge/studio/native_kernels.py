"""Launch Studio's CUDA kernels on the PyTorch stream used by each method."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.autograd.function import once_differentiable


_DTYPES = {torch.float32: ("float", np.float32), torch.float64: ("double", np.float64)}
_TEMPLATED_KERNELS = (
    "solid_blend_order",
    "solid_field_forward",
    "stochastic_median_forward",
    "surface_forward",
    "surface_backward",
    "pixel_forward",
    "pixel_backward",
    "bound_forward",
    "bound_backward",
    "grid_forward",
    "grid_backward",
    "grid_double_backward",
)


@lru_cache(maxsize=1)
def _module():
    try:
        import cupy
    except ImportError as exc:
        raise RuntimeError(
            "Studio CUDA kernels require the studio-cuda12 extra"
        ) from exc
    names = [
        f"{name}<{dtype}>"
        for name in _TEMPLATED_KERNELS
        for dtype, _ in _DTYPES.values()
    ]
    source = Path(__file__).with_suffix(".cu").read_text(encoding="utf-8")
    kernels = cupy.RawModule(
        code=source,
        options=("--std=c++14", "--fmad=false"),
        name_expressions=[
            *names, "depth_bin", "depth_blend<false>", "depth_blend<true>",
            "chart_basis", "apply_controls", "disk_forward", "disk_backward",
            "quadric_footprint_forward", "quadric_footprint_backward",
            "patch_keys", "patch_pixels<false>", "patch_pixels<true>",
            "bound_ewa_pixels<true>", "bound_ewa_pixels<false>", "bound_ewa_pixels<true, true>",
            "sf_photo<0>", "sf_photo<1>", "sf_photo<2>", "sf_photo<3>",
            "stochastic_project<true>", "stochastic_project<false>",
            "stochastic_keys", "stochastic_root", "stochastic_ncc", "scaffold_clip_tiles",
            "stochastic_hits<false, false>", "stochastic_hits<true, false>",
            "stochastic_hits<false, true>", "stochastic_hits<true, true>",
            "stochastic_adjoint<false>", "stochastic_adjoint<true>",
            "solid_keys", "solid_refine<4>", "solid_refine<2>",
            "solid_pixels<0>", "solid_pixels<1>", "solid_pixels<2>",
        ],
    )
    return cupy, kernels


def _launch(name, count, like, *args, templated=True):
    if not like.is_cuda or like.dtype not in _DTYPES:
        raise ValueError("Studio CUDA kernels require float32 or float64 CUDA tensors")
    if count == 0:
        return
    if any(isinstance(arg, torch.Tensor) and arg.device != like.device for arg in args):
        raise ValueError("Studio CUDA kernel inputs must be on the same device")
    cupy, kernels = _module()
    if templated:
        dtype, _ = _DTYPES[like.dtype]
        name = f"{name}<{dtype}>"
    stream = torch.cuda.current_stream(like.device)
    with cupy.cuda.Device(like.device.index):
        shared_stream = (
            cupy.cuda.Stream.from_external(stream)
            if hasattr(stream, "__cuda_stream__")
            else cupy.cuda.ExternalStream(stream.cuda_stream)
        )
        with shared_stream:
            # Older torch DLPack exporters reject bool. CUDA bool outputs
            # occupy one byte and must still share the caller's storage.
            arguments = tuple(
                cupy.from_dlpack(arg.detach().view(torch.uint8) if arg.dtype == torch.bool else arg.detach())
                if isinstance(arg, torch.Tensor) else arg
                for arg in args
            )
            kernels.get_function(name)(((count + 127) // 128,), (128,), arguments)



class _DepthBlend(torch.autograd.Function):
    """Batched PAGaS RGB and coverage for fixed cameras and fixed colors."""

    @staticmethod
    def forward(ctx, depth, ray, transforms, rgb, h, w, band):
        n, views = depth.numel(), transforms.shape[0]
        if (ray.shape != (views, n, 4) or transforms.shape != (views, 7)
                or rgb.shape != (n, 3) or depth.shape != (n,)
                or any(t.dtype != torch.float32 or not t.is_contiguous()
                       for t in (depth, ray, transforms, rgb))
                or any(t.requires_grad for t in (ray, transforms, rgb))):
            raise ValueError("PAGaS requires contiguous float32 ray data, fixed transforms and colors")
        head = torch.full((views, h+2, w+2), -1, dtype=torch.int32, device=depth.device)
        links = head.new_empty((views, n))
        # DepthEllipse contains three float4 values and a final scalar, aligned to 16 bytes.
        ellipse = depth.new_empty((views, n, 16))
        result = depth.new_empty((views, h, w, 4))
        size = tuple(np.int32(i) for i in (n, views, h, w))
        _launch("depth_bin", views*n, depth, depth, ray, transforms, *size,
                head, links, ellipse, templated=False)
        ctx.args = (*size, np.float32(band))
        _launch("depth_blend<false>", views*h*w, depth, ellipse, head, links,
                rgb, *ctx.args, result, np.uint64(0), np.uint64(0), templated=False)
        ctx.save_for_backward(ellipse, head, links, rgb, result)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        ellipse, head, links, rgb, result = ctx.saved_tensors
        update = result.new_zeros(rgb.size(0))
        _launch("depth_blend<true>", result.numel()//4, result, ellipse, head, links,
                rgb, *ctx.args, result, grad.contiguous(), update, templated=False)
        return update, None, None, None, None, None, None


def depth_blend(depth, rays, transforms, rgb, size, band):
    return _DepthBlend.apply(depth, rays, transforms, rgb, *size, band)


class _SurfaceComposite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, alpha, depth, color, normals, background, round_transmittance):
        rays, layers = alpha.shape
        accepted = torch.empty_like(alpha)
        remaining = torch.empty_like(alpha)
        weights = torch.empty_like(alpha)
        maps = alpha.new_empty((rays, 8))
        count = torch.empty(rays, dtype=torch.int32, device=alpha.device)
        _launch(
            "surface_forward",
            rays,
            alpha,
            alpha,
            depth,
            color,
            normals,
            background,
            np.int32(rays),
            np.int32(layers),
            np.int32(round_transmittance),
            accepted,
            remaining,
            weights,
            maps,
            count,
        )
        ctx.save_for_backward(
            depth, color, normals, background, accepted, remaining, weights, maps, count
        )
        return accepted, remaining, weights, maps

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_accepted, grad_remaining, grad_weights, grad_maps):
        depth, color, normals, background, accepted, remaining, weights, maps, count = (
            ctx.saved_tensors
        )
        rays, layers = depth.shape
        grad_alpha = torch.empty_like(accepted)
        grad_depth = torch.empty_like(depth)
        grad_color = torch.empty_like(color)
        grad_normals = torch.empty_like(normals)
        _launch(
            "surface_backward",
            rays,
            depth,
            depth,
            color,
            normals,
            background,
            accepted,
            remaining,
            weights,
            maps,
            count,
            grad_accepted.contiguous(),
            grad_remaining.contiguous(),
            grad_weights.contiguous(),
            grad_maps.contiguous(),
            np.int32(rays),
            np.int32(layers),
            grad_alpha,
            grad_depth,
            grad_color,
            grad_normals,
        )
        grad_background = None
        if ctx.needs_input_grad[4]:
            grad_background = (grad_maps[:, :3] * remaining[:, -1:]).sum(0)
        return grad_alpha, grad_depth, grad_color, grad_normals, grad_background, None


class _QuadricFootprint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, point, scale):
        cost = point.new_empty(point.shape[:-1])
        valid = torch.empty_like(cost, dtype=torch.bool)
        _launch("quadric_footprint_forward", cost.numel(), point, point, scale,
                np.int32(cost.numel()), cost, valid, templated=False)
        ctx.save_for_backward(point, scale)
        ctx.mark_non_differentiable(valid)
        return cost, valid

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, _valid):
        point, scale = ctx.saved_tensors
        grad_point, grad_scale = torch.empty_like(point), torch.empty_like(scale)
        _launch("quadric_footprint_backward", grad.numel(), point, point, scale,
                grad.contiguous(), np.int32(grad.numel()), grad_point, grad_scale, templated=False)
        return grad_point, grad_scale


def quadric_footprint(point, scales):
    """Evaluate a QGS tangent footprint and its local CUDA adjoint."""
    shape = (*point.shape[:-1], 3)
    return _QuadricFootprint.apply(point.contiguous(), scales.unsqueeze(-2).expand(shape).contiguous())


def stochastic_median_forward(peaks, inverse_width, alpha, anchor, transmittance):
    """Search for the stochastic solid's radial half-transmittance point."""
    rays, layers = peaks.shape
    depth = torch.empty_like(anchor)
    _launch("stochastic_median_forward", rays, peaks, peaks.contiguous(), inverse_width.contiguous(),
            alpha.contiguous(), anchor.contiguous(), transmittance.contiguous(),
            np.int32(rays), np.int32(layers), depth)
    return depth


def solid_blend_order(depth, alpha, arrival, depth_4x4, depth_2x2, width, first_ray):
    """Reorder SOF contributors through the 4x4, 2x2 and pixel queues."""
    rays, layers = depth.shape
    order = torch.empty_like(depth, dtype=torch.long)
    _launch(
        "solid_blend_order", rays, depth, depth.contiguous(), alpha.contiguous(),
        arrival.contiguous(), depth_4x4.contiguous(), depth_2x2.contiguous(),
        np.int32(width), np.int32(first_ray), np.int32(rays), np.int32(layers), order,
    )
    return order


def solid_field_forward(peak, quadratic, linear, constant, opacity, alpha, before, selected):
    """Return SOF crossing depth and occupancy with sequential transmittance."""
    rays, layers = peak.shape
    depth = peak.new_empty((rays, 1))
    samples = torch.empty_like(peak)
    occupancy = torch.empty_like(depth)
    _launch(
        "solid_field_forward", rays, peak, peak.contiguous(), quadratic.contiguous(),
        linear.contiguous(), constant.contiguous(), opacity.to(peak).contiguous(),
        alpha.contiguous(), before.contiguous(), selected.contiguous(),
        np.int32(rays), np.int32(layers), depth, samples, occupancy,
    )
    return depth, samples, occupancy


def surface_composite(alpha, depth, color, normals, background, *, round_transmittance=False):
    """Return per-hit alpha, remaining transmittance, weight and per-ray maps."""
    if (
        alpha.ndim != 2
        or depth.shape != alpha.shape
        or not alpha.shape[1]
        or color.shape != (*alpha.shape, 3)
        or normals.shape != color.shape
        or background.shape != (3,)
    ):
        raise ValueError("Incompatible surface compositing tensors")
    accepted, remaining, weights, maps = _SurfaceComposite.apply(
        alpha.contiguous(),
        depth.to(alpha).contiguous(),
        color.to(alpha).contiguous(),
        normals.to(alpha).contiguous(),
        background.to(alpha).contiguous(),
        round_transmittance,
    )
    rgb, normal_sum, mass, depth_mean = maps.split((3, 3, 1, 1), dim=-1)
    return accepted, remaining, weights, rgb, normal_sum, mass, depth_mean


class _PixelComposite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, offsets, alpha, color, depth):
        pixels = len(offsets) - 1
        remaining = torch.empty_like(alpha)
        maps = alpha.new_empty((pixels, 5))
        _launch(
            "pixel_forward",
            pixels,
            alpha,
            offsets,
            alpha,
            color,
            depth,
            np.int32(pixels),
            remaining,
            maps,
        )
        ctx.save_for_backward(offsets, alpha, color, depth, remaining)
        return maps

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_maps):
        offsets, alpha, color, depth, remaining = ctx.saved_tensors
        pixels = len(offsets) - 1
        grad_alpha = torch.empty_like(alpha)
        grad_color = torch.empty_like(color)
        grad_depth = torch.empty_like(depth)
        _launch(
            "pixel_backward",
            pixels,
            alpha,
            offsets,
            alpha,
            color,
            depth,
            remaining,
            grad_maps.contiguous(),
            np.int32(pixels),
            grad_alpha,
            grad_color,
            grad_depth,
        )
        return None, grad_alpha, grad_color, grad_depth


def pixel_composite(px, alpha, color, depth, pixels):
    """Composite depth-ordered hits grouped by flattened pixel index."""
    counts = torch.bincount(px, minlength=pixels)
    if (
        len(counts) != pixels
        or alpha.shape != px.shape
        or depth.shape != px.shape
        or color.shape != (len(px), 3)
    ):
        raise ValueError("Incompatible PAGaS pixel compositing tensors")
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    maps = _PixelComposite.apply(
        offsets,
        alpha.contiguous(),
        color.to(alpha).contiguous(),
        depth.to(alpha).contiguous(),
    )
    return maps.split((3, 1, 1), dim=-1)


class _BoundCenters(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vertices, faces, weights):
        samples = len(weights)
        count = len(faces) * samples
        centers = vertices.new_empty((count, 3))
        _launch(
            "bound_forward",
            count,
            vertices,
            vertices,
            faces,
            weights,
            np.int32(count),
            np.int32(samples),
            centers,
        )
        ctx.save_for_backward(vertices, faces, weights)
        return centers

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_centers):
        vertices, faces, weights = ctx.saved_tensors
        need_vertices, _, need_weights = ctx.needs_input_grad
        grad_vertices = torch.zeros_like(vertices) if need_vertices else None
        grad_weights = torch.zeros_like(weights) if need_weights else None
        count, samples = len(grad_centers), len(weights)
        _launch(
            "bound_backward",
            count,
            vertices,
            vertices,
            faces,
            weights,
            grad_centers.contiguous(),
            np.int32(count),
            np.int32(samples),
            np.bool_(need_vertices),
            np.bool_(need_weights),
            grad_vertices if need_vertices else np.uint64(0),
            grad_weights if need_weights else np.uint64(0),
        )
        return grad_vertices, None, grad_weights


def bound_centers(vertices, faces, weights):
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype != torch.int64
        or weights.ndim != 2
        or weights.shape[1] != 3
        or weights.dtype != vertices.dtype
    ):
        raise ValueError(
            "Incompatible SuGaR vertices, faces or barycentric coordinates"
        )
    return _BoundCenters.apply(
        vertices.contiguous(), faces.contiguous(), weights.contiguous()
    )


def grid_sample_torch(x, table, corners, scale, resolution):
    position = x * scale + 0.5
    base = position.floor()
    fraction = (position - base).unsqueeze(-2)
    coordinates = corners + base.long().unsqueeze(-2)
    a, b, c = coordinates.unbind(-1)
    if resolution:
        address = a + resolution * (b + resolution * c)
    else:
        address = a ^ (b * 2654435761) ^ (c * 805459861)
    # Lattice addresses wrap to unsigned 32 bits before reducing to the table size.
    address = (address & 0xFFFFFFFF) % len(table)
    weight = torch.where(corners.bool(), fraction, 1 - fraction).prod(-1)
    return (weight.unsqueeze(-1) * table[address]).sum(-2)


class _GridSample(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, table, scale, resolution):
        channels = table.shape[1]
        if channels not in (2, 4):
            raise ValueError("GSDF CUDA grids require two or four features per level")
        result = x.new_empty((len(x), channels))
        _, scalar = _DTYPES[x.dtype]
        _launch(
            "grid_forward",
            len(x),
            x,
            x,
            table,
            np.int32(len(x)),
            np.int32(channels),
            scalar(scale),
            np.uint32(resolution),
            np.uint32(len(table)),
            result,
        )
        ctx.save_for_backward(x, table)
        ctx.scale, ctx.resolution = scale, resolution
        return result

    @staticmethod
    def backward(ctx, grad_sample):
        x, table = ctx.saved_tensors
        need_x, need_table = ctx.needs_input_grad[:2]
        grad_x, grad_table = _GridGradient.apply(
            x,
            table,
            grad_sample.contiguous(),
            ctx.scale,
            ctx.resolution,
            need_x,
            need_table,
        )
        return grad_x, grad_table, None, None


class _GridGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, table, grad_sample, scale, resolution, need_x, need_table):
        _, scalar = _DTYPES[x.dtype]
        grad_x = torch.empty_like(x) if need_x else None
        grad_table = torch.zeros_like(table) if need_table else None
        _launch(
            "grid_backward",
            len(x),
            x,
            x,
            table,
            grad_sample,
            np.int32(len(x)),
            np.int32(table.shape[1]),
            scalar(scale),
            np.uint32(resolution),
            np.uint32(len(table)),
            np.bool_(need_x),
            np.bool_(need_table),
            grad_x if need_x else np.uint64(0),
            grad_table if need_table else np.uint64(0),
        )
        ctx.save_for_backward(x, table, grad_sample)
        ctx.scale, ctx.resolution = scale, resolution
        ctx.set_materialize_grads(False)
        return grad_x, grad_table

    @staticmethod
    @once_differentiable
    def backward(ctx, adjoint_x, adjoint_table):
        x, table, grad_sample = ctx.saved_tensors
        need_x, need_table, need_sample = ctx.needs_input_grad[:3]
        grad_x = torch.empty_like(x) if need_x else None
        grad_table = torch.zeros_like(table) if need_table else None
        grad_output = torch.empty_like(grad_sample) if need_sample else None
        _, scalar = _DTYPES[x.dtype]
        _launch(
            "grid_double_backward",
            len(x),
            x,
            x,
            table,
            grad_sample,
            adjoint_x.contiguous() if adjoint_x is not None else np.uint64(0),
            adjoint_table.contiguous() if adjoint_table is not None else np.uint64(0),
            np.int32(len(x)),
            np.int32(table.shape[1]),
            scalar(ctx.scale),
            np.uint32(ctx.resolution),
            np.uint32(len(table)),
            grad_x if need_x else np.uint64(0),
            grad_table if need_table else np.uint64(0),
            grad_output if need_sample else np.uint64(0),
        )
        return grad_x, grad_table, grad_output, None, None, None, None


def grid_sample(x, table, scale, resolution):
    if not x.is_cuda or x.dtype not in _DTYPES:
        raise ValueError("GSDF CUDA grids require float32 or float64 CUDA points")
    if not x.ndim or x.shape[-1] != 3 or table.ndim != 2 or not len(table):
        raise ValueError(
            "GSDF CUDA grids require 3D points and a nonempty feature table"
        )
    result = _GridSample.apply(
        x.reshape(-1, 3).contiguous(),
        table.to(x).contiguous(),
        scale,
        resolution,
    )
    return result.reshape(*x.shape[:-1], table.shape[1])


def chart_basis(points, centers, frames, heights, radius):
    columns = 32 * len(centers)
    values = np.empty((len(points), columns), dtype=np.float64)
    # Limit each dense basis tile to about 8 MiB on the GPU.
    rows_per_tile = max(1, (1 << 20) // columns)
    for start in range(0, len(points), rows_per_tile):
        tile = slice(start, start + rows_per_tile)
        xyz = torch.as_tensor(
            points[tile], device=centers.device, dtype=centers.dtype
        ).contiguous()
        coverage = xyz.new_empty(len(xyz))
        basis = xyz.new_empty((len(xyz), columns))
        _launch(
            "chart_basis",
            len(xyz),
            xyz,
            xyz,
            centers,
            frames,
            heights,
            np.int32(len(xyz)),
            np.int32(len(centers)),
            np.float64(radius),
            coverage,
            basis,
            templated=False,
        )
        if (coverage < 1e-14).any().item():
            raise ValueError(
                "Source charts do not cover the requested geometry or controls"
            )
        values[tile] = basis.cpu().numpy()
    return values


def apply_controls(centers, influence, gradient, support, delta, device):
    """Move SoftGS centers and evaluate Jacobians at centers and support probes."""
    count, controls, probes = len(centers), len(delta), len(support)
    if (
        centers.shape != (count, 3)
        or delta.shape != (controls, 3)
        or influence.shape != (count, controls)
        or gradient.shape != (count, controls, 3)
        or support.shape != (probes, controls, 3)
    ):
        raise ValueError("Incompatible SoftGS control coefficients")
    centers, influence, gradient, support, delta = (
        torch.as_tensor(array, dtype=torch.float64, device=device).contiguous()
        for array in (centers, influence, gradient, support, delta)
    )
    moved = torch.empty_like(centers)
    jac = centers.new_empty((count, 3, 3))
    support_jac = centers.new_empty((probes, 3, 3))
    _launch(
        "apply_controls",
        count + probes,
        centers,
        centers,
        influence,
        gradient,
        support,
        delta,
        np.int32(count),
        np.int32(probes),
        np.int32(controls),
        moved,
        jac,
        support_jac,
        templated=False,
    )
    return moved.cpu().numpy(), jac.cpu().numpy(), support_jac.cpu().numpy()
