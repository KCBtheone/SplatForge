"""Project oriented Gaussian planes and composite their image attributes."""

from dataclasses import dataclass
from math import ceil, pi, sqrt

import torch
import torch.nn.functional as F


TILE_SIZE = 16
DC_BASIS = 1 / sqrt(4 * pi)


def rotation_matrices(raw_quaternion):
    q = F.normalize(raw_quaternion, dim=-1)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x.square(), y.square(), z.square()
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack((
        1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
        2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
        2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
    ), dim=-1).reshape(-1, 3, 3)


def sh_colors(means, dc, rest, viewpoint, degree):
    base = 0.5 + DC_BASIS * dc[:, 0]
    if degree == 0:
        # Keep Adam's SH state active before the first order is enabled.
        return (base + 0.0 * rest[:, 0]).clamp_min(0)
    x, y, z = F.normalize(means - viewpoint, dim=1).unbind(-1)
    linear = sqrt(3 / (4 * pi))
    terms = [-linear * y, linear * z, -linear * x]
    if degree >= 2:
        diagonal = sqrt(15 / (4 * pi))
        terms.extend((
            diagonal * x * y, -diagonal * y * z,
            sqrt(5 / (16 * pi)) * (2 * z.square() - x.square() - y.square()),
            -diagonal * x * z, diagonal * 0.5 * (x.square() - y.square()),
        ))
    if degree == 3:
        xx, yy, zz = x.square(), y.square(), z.square()
        terms.extend((
            -sqrt(35 / (32 * pi)) * y * (3 * xx - yy),
            sqrt(105 / (4 * pi)) * x * y * z,
            -sqrt(21 / (32 * pi)) * y * (4 * zz - xx - yy),
            sqrt(7 / (16 * pi)) * z * (2 * zz - 3 * xx - 3 * yy),
            -sqrt(21 / (32 * pi)) * x * (4 * zz - xx - yy),
            sqrt(105 / (16 * pi)) * z * (xx - yy),
            -sqrt(35 / (32 * pi)) * x * (xx - 3 * yy),
        ))
    basis = torch.stack(terms, dim=1)
    return (base + (basis[..., None] * rest[:, :len(terms)]).sum(dim=1)).clamp_min(0)


@dataclass
class Geometry:
    means: torch.Tensor
    scale: torch.Tensor
    axes: torch.Tensor
    opacity: torch.Tensor

    @classmethod
    def from_parameters(cls, params):
        return cls(params["means"], params["log_scale"].exp(),
                   rotation_matrices(params["quat"]), params["opacity"].sigmoid())


def project(geometry, view):
    coordinates = geometry.means @ view.rotation.T + view.translation
    x, y, z = coordinates.unbind(-1)
    safe_z = z.clamp_min(0.2)
    centers = torch.stack((
        (view.width - 1) / 2 + view.fx * x / (safe_z + 1e-7),
        (view.height - 1) / 2 + view.fy * y / (safe_z + 1e-7),
    ), dim=-1)
    xf = (x / safe_z).clamp(-0.65 * view.width / view.fx, 0.65 * view.width / view.fx)
    yf = (y / safe_z).clamp(-0.65 * view.height / view.fy, 0.65 * view.height / view.fy)
    axes_as_rows = geometry.axes.transpose(1, 2).reshape(-1, 3)
    local_axes = (axes_as_rows @ view.rotation.T).reshape(-1, 3, 3).transpose(1, 2)
    scaled = local_axes * geometry.scale[:, None, :]
    a, b, c = scaled.unbind(1)
    screen_x = (a - xf[:, None] * c) * (view.fx / safe_z)[:, None]
    screen_y = (b - yf[:, None] * c) * (view.fy / safe_z)[:, None]
    covariance_xx = screen_x.square().sum(dim=1) + 0.3
    covariance_yy = screen_y.square().sum(dim=1) + 0.3
    covariance_xy = (screen_x * screen_y).sum(dim=1)
    determinant = covariance_xx * covariance_yy - covariance_xy.square()
    inv = determinant.clamp_min(1e-12).reciprocal()
    conic = torch.stack((covariance_yy * inv, -covariance_xy * inv, covariance_xx * inv,
                         geometry.opacity.flatten()), dim=-1)
    with torch.no_grad():
        midpoint = (covariance_xx + covariance_yy) * 0.5
        largest = midpoint + (midpoint.square() - determinant).clamp_min(0.1).sqrt()
        radius = (3 * largest.sqrt()).ceil()
        radius = torch.where((z > 0.2) & (determinant > 0) & torch.isfinite(radius), radius, 0.0)
    return centers, conic, coordinates, local_axes, radius


@torch.no_grad()
def tiles(centers, radius, depth, width, height):
    tile_shape = (ceil(width / TILE_SIZE), ceil(height / TILE_SIZE))
    limits = centers.new_tensor(tile_shape)
    low = torch.minimum(((centers - radius[:, None]) / TILE_SIZE).trunc().clamp_min(0), limits)
    high = torch.minimum(((centers + radius[:, None] + TILE_SIZE - 1) / TILE_SIZE).trunc().clamp_min(0), limits)
    extents = (high - low).clamp_min(0).to(torch.int32)
    counts = extents.prod(dim=1, dtype=torch.int32) * (radius > 0)
    starts = torch.cumsum(counts, 0, dtype=torch.int32) - counts
    ids = torch.repeat_interleave(counts)
    index = torch.arange(ids.numel(), device=centers.device, dtype=torch.int32) - starts[ids]
    span = extents[ids, 0]
    corners = low[ids].to(torch.int32)
    x = corners[:, 0] + torch.remainder(index, span)
    y = corners[:, 1] + torch.div(index, span, rounding_mode="floor")
    tile_id = y * tile_shape[0] + x
    # Positive IEEE float depths sort in their numerical order as integer keys.
    ranks = depth.contiguous().view(torch.int32)
    keys = tile_id.to(torch.int64) * (1 << 32) + ranks[ids]
    keys, order = keys.sort(stable=True)
    tile_keys = torch.arange(tile_shape[0] * tile_shape[1] + 1, device=centers.device,
                             dtype=torch.int64) * (1 << 32)
    offsets = torch.searchsorted(keys, tile_keys, out_int32=True)
    return offsets, ids[order].to(torch.int32), torch.where(counts > 0, radius, 0.0)


class _ScreenEvents(torch.autograd.Function):
    @staticmethod
    def forward(ctx, center, absolute, pixel):
        return center[:, None] - pixel[None]

    @staticmethod
    def backward(ctx, gradient):
        return gradient.sum(1), gradient.abs().sum(1), None


class _ColorAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, features, weights, strength):
        ctx.save_for_backward(image, features, weights)
        ctx.strength = strength
        return image

    @staticmethod
    def backward(ctx, gradient):
        image, features, weights = ctx.saved_tensors
        correction = torch.zeros_like(features)
        correction[:, 4:7] = ctx.strength * (
            weights.sum(dim=1, keepdim=True) * features[:, 4:7] - weights @ image[4:7].T
        )
        return gradient, correction, None, None


def torch_tiles(centers, absolute, shapes, features, background, offsets, sorted_ids,
                width, height, tile_size, cutoff, ray_weight, observe):
    """Differentiable reference used for small CPU runs and CUDA operator checks."""
    image = features.new_zeros((features.shape[1], height, width)) + shapes.sum() * 0
    transmission = features.new_ones((height, width))
    observed = torch.zeros(len(centers), device=centers.device, dtype=torch.int32)
    stride = ceil(width / tile_size)
    borders = offsets.tolist()
    for tile, (begin, end) in enumerate(zip(borders[:-1], borders[1:])):
        x, y = (tile % stride) * tile_size, (tile // stride) * tile_size
        w, h = min(tile_size, width - x), min(tile_size, height - y)
        if begin == end:
            image[:, y:y + h, x:x + w] = background[:, None, None]
            continue
        rows, columns = torch.meshgrid(torch.arange(y, y + h, device=centers.device),
                                       torch.arange(x, x + w, device=centers.device), indexing="ij")
        pixels = torch.stack((columns.flatten(), rows.flatten()), dim=1)
        ids = sorted_ids[begin:end].long()
        dx, dy = _ScreenEvents.apply(centers[ids], absolute[ids], pixels).unbind(-1)
        a, b, c, opacity = shapes[ids].T[:, :, None]
        distance = a * dx.square() + 2 * b * dx * dy + c * dy.square()
        raw = opacity * (-0.5 * distance).exp()
        clamped = raw.clamp_max(0.99)
        # The released renderer differentiates the falloff through the alpha cap.
        alpha = raw + (clamped - raw).detach()
        alpha = torch.where((distance >= 0) & (distance <= cutoff) & (clamped >= 1 / 255), alpha, 0.0)
        alpha = torch.where((1 - alpha.detach()).cumprod(0) >= 1e-4, alpha, 0.0)
        remaining = (1 - alpha).cumprod(0)
        prior = torch.cat((torch.ones_like(remaining[:1]), remaining[:-1]), dim=0)
        weight = prior * alpha
        tile_image = features[ids].T @ weight + background[:, None] * remaining[-1]
        if ray_weight > 0:
            tile_image = _ColorAdjoint.apply(tile_image, features[ids], weight.detach(), ray_weight)
        image[:, y:y + h, x:x + w] = tile_image.reshape(-1, h, w)
        transmission[y:y + h, x:x + w] = remaining[-1].detach().reshape(h, w)
        if observe:
            observed.index_add_(0, ids, ((prior > 0.5) & (weight > 0)).sum(1, dtype=torch.int32))
    return image, transmission, observed


@dataclass
class Render:
    depth: torch.Tensor
    normals: torch.Tensor
    distance: torch.Tensor
    alpha: torch.Tensor
    rgb: torch.Tensor
    uncertainty: torch.Tensor
    observed: torch.Tensor
    radii: torch.Tensor
    centers: torch.Tensor
    absolute: torch.Tensor


def render(geometry, view, recipe, *, colors=None, labels=None, ray_weight=0.0,
           observe=False, absolute_stats=False, observation_only=False, backend="cuda"):
    centers, shapes, coordinates, axes, radii = project(geometry, view)
    if absolute_stats:
        centers.retain_grad()
    absolute = torch.zeros_like(centers, requires_grad=absolute_stats)
    offsets, ids, radii = tiles(centers, radii, coordinates[:, 2], view.width, view.height)
    if observation_only:
        packed = centers.new_empty((len(centers), 0))
    else:
        smallest = geometry.scale.argmin(1)
        plane_normal = axes.gather(2, smallest[:, None, None].expand(-1, 3, 1)).squeeze(2)
        signed_distance = (plane_normal * coordinates).sum(1, keepdim=True)
        plane_normal = torch.where(signed_distance > 0, -plane_normal, plane_normal)
        attributes = [plane_normal, signed_distance.abs()]
        if colors is not None:
            attributes.append(colors)
        if labels is not None:
            attributes.append(labels[:, None].to(centers.dtype))
        packed = torch.cat(attributes, dim=1)
    background = centers.new_zeros(packed.shape[1])
    if recipe.white_background and colors is not None:
        background[4:7] = 1
    if backend == "cuda":
        from .raster_cuda import TileRaster

        rasterize = TileRaster.apply
    elif backend == "torch":
        rasterize = torch_tiles
    else:
        raise ValueError(f"Unknown raster backend {backend}")
    values, trans, observed = rasterize(centers, absolute, shapes, packed, background,
                                        offsets, ids, view.width, view.height, TILE_SIZE,
                                        recipe.trunc_sigma ** 2, ray_weight, observe)
    if observation_only:
        return observed
    normals, distance = values[:3], values[3]
    _, rays = view.pixels()
    normal_cos = (normals.permute(1, 2, 0) * rays).sum(2)
    depth = -distance / (normal_cos + 1e-8)
    return Render(depth, normals, distance, 1 - trans, values[4:7], values[7:8],
                  observed, radii, centers, absolute)


def depth_normals(depth, rays):
    xyz = depth[..., None] * rays
    x = xyz[1:-1, 2:] - xyz[1:-1, :-2]
    y = xyz[:-2, 1:-1] - xyz[2:, 1:-1]
    interior = F.normalize(torch.linalg.cross(x, y, dim=-1), dim=-1)
    return F.pad(interior.permute(2, 0, 1), (1, 1, 1, 1))
