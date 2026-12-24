"""QGS multiview supervision on the Studio camera grid."""

import random

import torch
import torch.nn.functional as F

from .multiview import sample_image, surface_neighbors


def _project(points, K):
    uvz = points @ K.T
    z = uvz[..., 2:]
    safe_z = torch.where(z.abs() > 1e-10, z, torch.ones_like(z))
    return uvz[..., :2] / safe_z


def _roundtrip(points, pixels, source, target, depth):
    transform = target.world_to_camera @ source.camera_to_world
    rotation, offset = transform[:3, :3], transform[:3, 3]
    near = points.reshape(-1, 3) @ rotation.T + offset
    uv = _project(near, target.K)
    inside = ((near[:, 2] > 0.1)
              & (uv[:, 0] > 0) & (uv[:, 0] < target.width)
              & (uv[:, 1] > 0) & (uv[:, 1] < target.height))
    indices = inside.nonzero().flatten()
    near = near[indices]
    sampled = sample_image(depth, uv[indices], padding="border")
    back = (near * (sampled / near[:, 2:]) - offset) @ rotation
    error = (_project(back, source.K) - pixels[indices]).norm(dim=-1)
    # A sample at the source projection's pole has no pixel residual.
    finite = (back[:, 2].abs() > 1e-10) & torch.isfinite(error)
    return indices[finite], error[finite], transform


def _patch_errors(source_image, target_image, pixels, normals, distances,
                  source, target, transform, radius):
    axis = torch.arange(-radius, radius + 1, dtype=pixels.dtype, device=pixels.device)
    offsets = torch.cartesian_prod(axis, axis)
    source_xy = pixels[:, None] + offsets
    distance = torch.where(distances.abs() < 1e-5, 1e-5, distances)
    plane = transform[:3, :3] + transform[:3, 3, None] * (normals / distance[:, None])[:, None]
    warp = target.K @ plane @ torch.linalg.inv(source.K)
    projected = F.pad(source_xy, (0, 1), value=1.) @ warp.transpose(1, 2)
    target_xy = projected[..., :2] / (projected[..., 2:] + 1e-10)
    first = sample_image(source_image, source_xy).squeeze(-1)
    second = sample_image(target_image, target_xy).squeeze(-1)
    first = first - first.mean(-1, keepdim=True)
    second = second - second.mean(-1, keepdim=True)
    cross = (first * second).sum(-1)
    variance = first.square().sum(-1) * second.square().sum(-1)
    return (1 - cross.square() / (variance + 1e-8)).clamp(0, 2)


def qgs_multiview_losses(pipeline, sample, output, step):
    cfg = pipeline.config.loss
    if cfg.multiview <= 0 or not 7000 < step + 1 < 30000:
        return {}
    candidates = surface_neighbors(pipeline.data, sample["index"])
    if not candidates:
        return {}
    neighbor = pipeline.data.sample(random.choice(candidates), pipeline.model.device)
    source, target = sample["camera"], neighbor["camera"]
    other_depth = pipeline.render(target).depth
    rays = pipeline.ops("camera.pixel_rays@1", source.K, width=source.width, height=source.height)
    points = rays * output.depth
    pixels = _project(rays, source.K).reshape(-1, 2)
    indices, errors, transform = _roundtrip(points, pixels, source, target, other_depth)
    visible = errors < cfg.multiview_pixel_threshold
    indices, errors = indices[visible], errors[visible]
    if indices.numel() == 0:
        return {}
    weights = (-errors.detach()).exp()
    terms = {"multiview_geometry": cfg.multiview * cfg.multiview_geometry * (weights * errors).mean()}
    if cfg.multiview_photometric <= 0:
        return terms
    if indices.numel() > 102400:
        rows = torch.randperm(indices.numel(), device=indices.device)[:102400]
        indices, weights = indices[rows], weights[rows]

    # The warp uses the signed depth-derived plane and the source image mask.
    # Its plane distance uses the normal before applying that mask.
    normals = torch.zeros_like(points)
    vertical = points[2:, 1:-1] - points[:-2, 1:-1]
    horizontal = points[1:-1, 2:] - points[1:-1, :-2]
    normals[1:-1, 1:-1] = F.normalize(torch.linalg.cross(vertical, horizontal), dim=-1)
    flat_normals = normals.reshape(-1, 3)[indices]
    distances = (flat_normals * points.reshape(-1, 3)[indices]).sum(-1)
    flat_normals = flat_normals * sample["mask"].detach().reshape(-1, 1)[indices]
    rgb_to_gray = points.new_tensor([0.299, 0.587, 0.114])
    reference = (sample.get("raw_image", sample["image"]) @ rgb_to_gray).unsqueeze(-1)
    other = (neighbor.get("raw_image", neighbor["image"]) @ rgb_to_gray).unsqueeze(-1)
    costs = []
    chunk = 102400 if getattr(pipeline.config, "author_recipe", False) else 4096
    for rows in torch.arange(len(indices), device=indices.device).split(chunk):
        costs.append(_patch_errors(reference, other, pixels[indices[rows]],
                                   flat_normals[rows], distances[rows], source, target,
                                   transform, cfg.patch_radius))
    costs = torch.cat(costs)
    accepted = costs < 0.9
    if accepted.any():
        terms["multiview_photometric"] = (cfg.multiview * cfg.multiview_photometric
                                         * (weights[accepted] * costs[accepted]).mean())
    return terms
