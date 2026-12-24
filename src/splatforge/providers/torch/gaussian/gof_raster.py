"""DTU GOF ray integration with an explicit CUDA implementation.

The matrix U has columns along the camera-space principal directions scaled
by inverse standard deviation. The quadratic form is ||U.T @ delta||^2.
Projection is used for discrete membership and growth statistics only.
"""
from functools import lru_cache
import os
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

from ...._paths import output_path
from .reference import rotation_matrix, sh_color


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load

    root = os.environ.get("TORCH_EXTENSIONS_DIR")
    if not root:
        raise RuntimeError("Set TORCH_EXTENSIONS_DIR for cuda-gof-dtu")
    build = output_path(Path(root) / "gof_dtu")
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="sf_gof_dtu", sources=[str(Path(__file__).with_suffix(".cu"))],
        build_directory=str(build), extra_cuda_cflags=["-O3"], extra_cflags=["-O3"],
    )


def filtered(scales, opacity, sigma):
    variance = scales.square()
    blurred = variance + sigma.reshape(-1, 1).square()
    return blurred.sqrt(), opacity * (variance / blurred).prod(-1).sqrt()


class _CameraPolynomial(torch.autograd.Function):
    @staticmethod
    def forward(ctx, center, axes, scales, opacity, color):
        ctx.save_for_backward(center, axes, scales)
        return extension().coefficients(center, axes, scales, opacity, color)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        dc, dr, ds = extension().coefficient_adjoint(*ctx.saved_tensors, grad.contiguous())
        return dc, dr, ds, grad[:, 3], grad[:, 13:]


def _ray_coefficients(center, axes, scales, opacity, color):
    """Pack the camera-space quadratic with linear and constant terms.

    Keep sorting depth in lane 2. The diagonal and cyclic off-diagonal
    lanes describe a symmetric matrix. The CUDA consumer accumulates
    adjoints in this basis before propagating them to the Gaussian.
    """
    if center.is_cuda:
        return _CameraPolynomial.apply(center.contiguous(), axes.contiguous(),
                                       scales.contiguous(), opacity.contiguous(), color.contiguous())
    v = scales.double()
    precision = (v.square() + 1.e-7).reciprocal()
    if torch.is_grad_enabled() and scales.requires_grad:
        precision = precision.detach() * (v.detach() / v).square()
    local = torch.bmm(center[:, None], axes).squeeze(1)
    weighted = (axes * precision[:, None]).float()
    q = torch.bmm(weighted, axes.transpose(1, 2))
    linear = -torch.bmm(weighted, local[..., None]).squeeze(2)
    constant = (local.square() * precision).sum(1).float()
    extra = torch.stack((q[:, 0, 1], q[:, 1, 2], q[:, 2, 0],
                         linear[:, 2], constant, torch.zeros_like(constant)), 1)
    return torch.cat((linear[:, :2], center[:, 2:], opacity[:, None],
                      q.diagonal(dim1=1, dim2=2), extra, color), 1)


def prepare(means, quats, scales, opacity, color, camera, *,
            author_scale_gradient=False, quadratic=False):
    """Build ray parameters and discrete, half-open 16-pixel tile rectangles."""
    w, h = camera.width, camera.height
    r = camera.world_to_camera[:3, :3]
    center = means @ r.T + camera.world_to_camera[:3, 3]
    # One tall GEMM. Avoid batched small inverse covariance factorizations.
    axes = (rotation_matrix(quats).transpose(1, 2).reshape(-1, 3) @ r.T)
    axes = axes.reshape(-1, 3, 3).transpose(1, 2)
    # GOF regularizes the inverse variance in the ray quadratic only.
    # Its projected footprint, tetrahedron seeds and opacity still use the
    # original low-pass scales. A thin axis can be smaller than sqrt(1e-7).
    with torch.no_grad():
        focal = camera.K.diagonal()[:2]
        size = center.new_tensor([w, h])
        z = center[:, 2:3]
        ratio = center[:, :2] / z.clamp_min(0.2)
        xy = ratio * focal + (size - 1) / 2
        limit = 0.65 * size / focal
        slope = ratio.clamp(-limit, limit)
        projected = (axes[:, :2] - slope[:, :, None] * axes[:, 2:3])
        projected = projected * scales[:, None] * (focal / z.clamp_min(0.2))[:, :, None]
        a, b = projected.unbind(1)
        xx, yy, xy_cov = a.square().sum(1), b.square().sum(1), (a * b).sum(1)
        det = xx * yy - xy_cov.square()
        mid = (xx + yy) * 0.5
        radius = (3 * (mid + (mid.square() - det).clamp_min(0.1).sqrt()).sqrt()).ceil()
        grid = torch.div(size + 15, 16, rounding_mode="floor")
        lo = ((xy - radius[:, None]) / 16).clamp_min(0).minimum(grid).int()
        hi = ((xy + radius[:, None] + 15) / 16).clamp_min(0).minimum(grid).int()
        visible = (z[:, 0] > 0.2) & (det > 0) & (hi > lo).all(1)
        rect = torch.cat([lo, hi], dim=1).masked_fill_(~visible[:, None], 0)
        radius = radius.masked_fill(~visible, 0)
        conic = torch.stack((yy, -xy_cov, xx), 1) / det.masked_fill(~visible, 1)[:, None]
        screen = torch.cat((xy, conic), 1)
        # In the expanded representation the footprint coefficient is rounded
        # after the regularized ratio and square root. Earlier rounding can
        # reverse the thin-axis adjoint as the polynomial terms cancel.
        area = det.double() if quadratic else det
        energy = torch.where(det > 1e-6, (area / (area + 1e-6) + 1e-6).sqrt(), 0).to(det.dtype)
    if quadratic:
        if not author_scale_gradient:
            raise ValueError("quadratic GOF requires the author scale gradient")
        packed = _ray_coefficients(center, axes, scales, opacity * energy, color)
    else:
        inv = (scales.square() + 1.e-7).rsqrt()
        if author_scale_gradient and torch.is_grad_enabled() and scales.requires_grad:
            # The reference uses dQ/ds = -2Q/s for the precision eigenvalue.
            # The opacity filter is differentiated separately.
            inv = inv.detach() * (scales.detach() / scales)
        u = axes * inv[:, None, :]
        packed = torch.cat((center, (opacity * energy)[:, None], u.flatten(1), color), dim=1)
    return packed, screen, radius, rect


def members(packed, rect, width, height):
    columns, rows = (width + 15) // 16, (height + 15) // 16
    n = len(packed)
    if not n:
        raise ValueError("GOF needs at least one Gaussian")
    with torch.no_grad():
        counts = (rect[:, 2:] - rect[:, :2]).prod(1)
        ends = counts.cumsum(0)
        total = int(ends[-1])
        if total >= 2**31:
            raise OverflowError("GOF tile list too large")
        order = packed[:, 2].argsort(stable=True)
        keys = extension().emit(rect, ends, order, columns, total).sort().values
        boundaries = torch.arange(columns * rows + 1, device=keys.device) * n
        offsets = torch.searchsorted(keys, boundaries, out_int32=True)
        ids = order[keys.remainder(n)].int()
    return offsets, ids


class _Raster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, packed, screen, starts, ids, focal, stats, width, height, counters, quadratic):
        op = extension().raster_quadratic if quadratic else extension().raster
        image, aux, limits = op(packed, starts, ids, focal, width, height)
        ctx.quadratic = quadratic
        ctx.save_for_backward(packed, screen, starts, ids, focal, aux, limits)
        ctx.stats, ctx.counters = stats, counters
        counters["ray_forward"] += 1
        return image

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        op = extension().reverse_quadratic if ctx.quadratic else extension().reverse
        params, stats = op(*ctx.saved_tensors, grad.contiguous())
        ctx.stats.copy_(stats)
        ctx.counters["ray_backward"] += 1
        return (params,) + (None,) * 9


def raster(packed, screen, rect, camera, counters, *, quadratic=False):
    if (packed.device.type != "cuda" or packed.dtype != torch.float32
            or camera.K.device != packed.device or camera.K.dtype != packed.dtype):
        raise ValueError("cuda-gof-dtu requires a CUDA float32 scene and camera")
    offsets, ids = members(packed, rect, camera.width, camera.height)
    stats = packed.new_zeros((len(packed), 3))
    image = _Raster.apply(packed, screen, offsets, ids, camera.K.diagonal()[:2].contiguous(),
                          stats, camera.width, camera.height, counters, quadratic)
    return image, stats


class GOFRaster:
    def __init__(self, config, *, mode, **kwargs):
        if mode != "gof" or config.tile_size != 16 or any(config.background):
            raise ValueError("cuda-gof-dtu requires GOF, 16-pixel tiles and black background")
        self.sigma = None
        self.author_scale_gradient = False
        self.quadratic = False
        self.counts = dict(ray_forward=0, ray_backward=0)

    def render(self, scene, camera, *, selected=None):
        from ....studio.renderers import RenderOutput

        if selected is not None or self.sigma is None or len(self.sigma) != len(scene.means):
            raise ValueError("GOF requires a current sampling filter and no selection mask")
        scale, opacity = filtered(scene.scales, scene.opacities, self.sigma)
        r = camera.world_to_camera[:3, :3]
        origin = -(camera.world_to_camera[:3, 3] @ r)
        colors = sh_color(scene.sh, scene.means - origin, degree=scene.sh_degree)
        args, screen, radii, rect = prepare(
            scene.means, scene.quats, scale, opacity, colors, camera,
            author_scale_gradient=self.author_scale_gradient, quadratic=self.quadratic,
        )
        if self.quadratic:
            image, stats = raster(args, screen, rect, camera, self.counts, quadratic=True)
        else:
            image, stats = raster(args, screen, rect, camera, self.counts)
        xy = screen[:, :2]
        xy.gof_statistics = stats
        rgb, numerator, median, coverage, distortion = image.split((3, 3, 1, 1, 1), -1)
        zero = torch.zeros_like(median)
        return RenderOutput(
            rgb, coverage, median, torch.nn.functional.normalize(numerator, dim=-1),
            None, distortion, median, zero, zero, projected_means=xy, projected_radii=radii,
            normal_numerator=numerator, distortion_profile="l2",
        )
