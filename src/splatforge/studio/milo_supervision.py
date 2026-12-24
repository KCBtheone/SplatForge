"""MILo depth fusion, mesh supervision and occupancy losses."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .milo_raster import camera_vertices


@dataclass
class DepthObservation:
    camera: object
    depth: torch.Tensor
    valid: torch.Tensor


def _depth_image(value):
    return value.squeeze(-1) if value.ndim == 3 else value


def projected_depth(points, observation):
    """Sample a top-down rendered depth image at original pinhole coordinates."""
    camera = observation.camera
    view = camera_vertices(points, camera)
    z = view[:, 2]
    safe_z = torch.where(z > 0, z, torch.ones_like(z))
    projected = view @ camera.K.to(points).T
    u, v = (projected[:, :2] / safe_z[:, None]).unbind(-1)
    in_fov = (z > 0) & (u >= 0) & (u < camera.width) & (v >= 0) & (v < camera.height)
    grid = torch.stack((2 * u / camera.width - 1, 2 * v / camera.height - 1), -1)[None, None]
    image = _depth_image(observation.depth).to(points)
    valid_image = _depth_image(observation.valid).to(points)
    if image.shape != (camera.height, camera.width) or valid_image.shape != image.shape:
        raise ValueError("depth and validity must match the original camera resolution")
    # A site samples one pixel; no blending across foreground/background edges.
    depth = F.grid_sample(image[None, None], grid, mode="nearest", align_corners=False).reshape(-1)
    present = F.grid_sample(valid_image[None, None], grid, mode="nearest", align_corners=False).reshape(-1) > 0
    return z, depth, in_fov, present & torch.isfinite(depth) & (depth > 0)


@torch.no_grad()
def fuse_signed_distances(points, observations, *, truncation=None):
    """Fuse projected depth differences and return the number of valid depth rays.

    With a truncation band, a surface far in front of a site occludes it.
    That ray has no distance measurement at this site. If every ray occludes
    the site it is inside, while sites with no depth rays remain unobserved.
    """
    total = points.new_zeros(len(points))
    count = torch.zeros(len(points), dtype=torch.long, device=points.device)
    if truncation is not None:
        measured = torch.zeros_like(count)
    for observation in observations:
        z, depth, in_fov, present = projected_depth(points, observation)
        valid = in_fov & present
        count += valid.to(torch.long)
        delta = depth - z
        if truncation is not None:
            valid &= delta >= -truncation
            measured += valid.to(torch.long)
            delta = delta.clamp_max(truncation)
        total += torch.where(valid, delta, 0)
    if truncation is not None:
        distances = total / measured.clamp_min(1)
        return torch.where((count > 0) & (measured == 0), -truncation, distances), count
    return total / count.clamp_min(1), count


@torch.no_grad()
def fuse_pivot_tsdf(points, observations, truncation, *, binary=False):
    total = points.new_zeros(len(points))
    count = torch.zeros_like(total, dtype=torch.long)
    inside = torch.ones_like(total, dtype=torch.bool) if binary else None
    for observation in observations:
        camera = observation.camera
        xyz = camera_vertices(points, camera)
        z = xyz[:, 2]
        size = points.new_tensor([camera.width, camera.height])
        pixels = xyz[:, :2] * camera.K.diag()[:2].to(points) / z.clamp_min(.01)[:, None] + (size - 1) / 2
        valid = (z > .01) & (z < 100) & ((pixels >= 0) & (pixels <= size - 1)).all(-1)
        grid = (2 * pixels / (size - 1).clamp_min(1) - 1).reshape(1, -1, 1, 2)
        image = _depth_image(observation.depth).to(points)
        depth = F.grid_sample(image[None, None], grid, mode='nearest' if binary else 'bilinear',
                              padding_mode='border', align_corners=True).reshape(-1)
        sdf = ((depth - z) / truncation).clamp_max(1)
        valid &= (depth > 0) & (sdf >= -1) & torch.isfinite(depth)
        if binary:
            inside &= ~valid | (sdf < 0)
        else:
            total += torch.where(valid, sdf, 0.)
        count += valid.long()
    field = inside if binary else torch.where(count > 0, total / count.clamp_min(1), -1.)
    return field, count


@torch.no_grad()
def raw_sdf_initialization(signed_distances, distance_scale):
    """Explicit distance scale; nearest representable interior tanh endpoints."""
    scale = torch.as_tensor(distance_scale, dtype=signed_distances.dtype, device=signed_distances.device)
    if not bool(torch.isfinite(scale).all() & (scale > 0).all()):
        raise ValueError("SDF initialization needs a finite positive distance scale")
    limit = torch.nextafter(signed_distances.new_tensor(1.), signed_distances.new_tensor(0.))
    return torch.atanh((signed_distances / scale).clamp(-limit, limit))


@torch.no_grad()
def mesh_interior_labels(points, observations):
    """Inside only if occluded by a surface in every in-FOV training view.

    A background/hole ray cannot prove interior, and a point outside every view
    is unobserved rather than vacuously inside. These labels use mesh renders.
    """
    inside = torch.ones(len(points), dtype=torch.bool, device=points.device)
    seen = torch.zeros_like(inside)
    for observation in observations:
        z, depth, in_fov, present = projected_depth(points, observation)
        inside &= ~in_fov | (present & (z > depth))
        seen |= in_fov
    return inside & seen


def volumetric_normal_loss(rendered_normal, depth_normal, valid):
    if rendered_normal.shape != depth_normal.shape or rendered_normal.shape[-1] != 3 or valid.shape != rendered_normal.shape[:-1]:
        raise ValueError("normal maps need a matching spatial validity mask")
    a = torch.where(valid[..., None], rendered_normal, 0)
    b = torch.where(valid[..., None], depth_normal, 0)
    return torch.where(valid, 1 - (a * b).sum(-1), 0).sum()


def mesh_consistency_losses(gaussian_depth, depth_normal, mesh_render, valid):
    if valid.shape != mesh_render.valid.shape or _depth_image(gaussian_depth).shape != valid.shape:
        raise ValueError("Gaussian/mesh depth maps and validity must share a resolution")
    valid = valid & mesh_render.valid
    difference = torch.where(valid, _depth_image(gaussian_depth) - _depth_image(mesh_render.depth), 0)
    depth = torch.log1p(difference.abs()).sum()
    normal = volumetric_normal_loss(depth_normal, mesh_render.normals, valid)
    return {"mesh_depth": .05 * depth, "mesh_normal": .05 * normal}


def mesh_image_means(gaussian_depth, gaussian_normal, mesh_render, scene_extent):
    depth = _depth_image(mesh_render.depth)
    rasterized = depth > 0
    delta = (_depth_image(gaussian_depth) - depth).abs() / scene_extent
    agreement = (gaussian_normal * mesh_render.normals).sum(-1).abs()
    return {
        "mesh_depth": .05 * torch.where(rasterized, torch.log1p(delta), 0).mean(),
        "mesh_normal": .05 * torch.where(rasterized, 1 - agreement, 0).mean(),
    }


def occupancy_means(raw_sdf, interior_labels):
    # Our pivot array stores the center first. With this signed-field
    # parameterization s=tanh(raw), occupancy=(1-s)/2=sigmoid(-2*raw).
    logits = -2 * raw_sdf
    labels = interior_labels.to(logits)
    center_penalty = (.5 - logits[:, 0].sigmoid()).relu().mean()
    # The published code takes scalar BCE first, then the positive-label fraction.
    label_penalty = F.binary_cross_entropy_with_logits(logits, labels) * labels.gt(.5).to(logits).mean()
    return {"mesh_erosion": .005 * center_penalty, "mesh_interior": .005 * label_penalty}


def sdf_regularizers(raw_sdf, interior_labels):
    if raw_sdf.ndim != 2 or raw_sdf.shape[1] != 9 or interior_labels.shape != raw_sdf.shape:
        raise ValueError("nine raw SDF values and mesh-derived interior labels required per pivot")
    sdf = raw_sdf.tanh()
    erosion = sdf[:, 0].relu().sum()
    # BCE(sigmoid(-f),1) = softplus(f); outside sites have no BCE term.
    interior = torch.where(interior_labels, F.softplus(sdf), 0).sum()
    return {"mesh_erosion": .005 * erosion, "mesh_interior": .005 * interior}
