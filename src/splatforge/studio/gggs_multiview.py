"""Continuous Gaussian depth queries and half-pixel patches for GGGS."""

import random

import torch
import torch.nn.functional as F

from ..providers.torch.gaussian.reference import rotation_matrix
from .methods.surface_rays import GGGS_TILE, conditional_gaussians, conditional_ray, gggs_median, gggs_tile_bounds
from .multiview import sample_image, surface_neighbors


def centered_intrinsics(camera):
    intrinsics = camera.K.clone()
    intrinsics[:2, 2] = intrinsics.new_tensor([(camera.width - 1) / 2, (camera.height - 1) / 2])
    return intrinsics


def sample_solid(scene, camera, target_points, event_budget):
    """Evaluate the target-view median along the rays through target-space points."""
    shape = target_points.shape
    target = target_points.reshape(-1, 3)
    depth = target[:, 2:]
    ray = target / depth.clamp_min(.2)
    K = centered_intrinsics(camera)
    pixels = (ray @ K.T)[:, :2]
    limit = pixels.new_tensor((camera.width - 1, camera.height - 1))
    alive = (depth[:, 0] > .2) & ((pixels >= 0) & (pixels <= limit)).all(-1)
    depth_map = torch.zeros_like(depth)
    view = camera.world_to_camera
    center = scene.means @ view[:3, :3].T + view[:3, 3]
    visible = torch.where(center[:, 2] > .2)[0]
    if not alive.any() or len(visible) == 0:
        return depth_map.expand_as(target).reshape(shape), torch.zeros_like(alive).reshape(shape[:-1])
    sorted_ids = visible[center[visible].norm(dim=-1).argsort(stable=True)]
    basis = view[:3, :3] @ rotation_matrix(scene.quats[sorted_ids])
    widths = scene.scales[sorted_ids].clamp_min(1e-8)
    focal, pp = K.diag()[:2], K[:2, 2]
    view_limit = 0.65 * focal.new_tensor([camera.width, camera.height]) / focal
    params = conditional_gaussians(center[sorted_ids], basis, widths, .2,
                                   training_adjoint=True, view_limit=view_limit)
    opacity = scene.opacities[sorted_ids]
    uv, footprint = params[:2]
    center_xy = uv * focal + pp
    _, lower, upper = gggs_tile_bounds(center_xy, footprint, focal, camera.width, camera.height)
    indices = alive.nonzero().flatten()
    tile_coords = ((pixels[indices].detach() + 0.5) / GGGS_TILE).long()
    tile_count_x = (camera.width + GGGS_TILE - 1) // GGGS_TILE
    tile_id = tile_coords[:, 1] * tile_count_x + tile_coords[:, 0]
    for tile in tile_id.unique().tolist():
        cell = pixels.new_tensor([tile % tile_count_x, tile // tile_count_x])
        rows = ((upper > cell) & (lower <= cell)).all(-1)
        subset = torch.where(rows)[0]
        if not len(subset):
            continue
        local_parameters = tuple(item[subset] for item in params)
        for selected in indices[tile_id == tile].split(max(1, event_budget // len(subset))):
            cost, peak, precision, _ = conditional_ray(ray[selected], local_parameters)
            opacity_at_pixel = opacity[subset] * (-.5 * cost).exp()
            alpha = opacity_at_pixel + (opacity_at_pixel.clamp_max(.99) - opacity_at_pixel).detach()
            alpha = torch.where(alpha >= 1 / 255, alpha, 0.)
            remaining = (1 - alpha).cumprod(-1)
            alpha = torch.where(remaining >= 1e-4, alpha, 0.)
            before = F.pad(remaining[:, :-1], (1, 0), value=1.)
            position = torch.arange(len(subset), device=alpha.device)
            last = torch.where((before > .5) & (alpha > 0), position, -1).amax(-1, keepdim=True)
            coarse = peak.gather(-1, last.clamp_min(0))
            depth_map[selected] = gggs_median(peak, precision, alpha, coarse, ray[selected].norm(dim=-1, keepdim=True))
    return (ray * depth_map).reshape(shape), (depth_map[:, 0] > 0).reshape(shape[:-1])


def patch_correlation(depth, normals, pixels, reference, target, relative, first, second):
    """Squared correlation of the 49 half-pixel samples in the warped plane patch."""
    K, target_K = centered_intrinsics(reference), centered_intrinsics(target)
    rays = F.pad(pixels, (0, 1), value=1.) @ torch.linalg.inv(K).T
    signed_distance = (rays * normals).sum(-1) * depth
    nonzero = signed_distance.abs() > 1e-10
    safe = torch.where(nonzero, signed_distance, 1.)
    warp = relative[:3, :3] + relative[:3, 3, None] * (normals / safe[:, None])[:, None]
    homography = target_K @ warp @ torch.linalg.inv(K)
    axis = torch.arange(-3, 4, dtype=pixels.dtype, device=pixels.device) * .5
    xy = pixels[:, None] + torch.cartesian_prod(axis, axis)
    projection = F.pad(xy, (0, 1), value=1.) @ homography.transpose(1, 2)
    z = projection[..., 2:]
    projected = projection[..., :2] / torch.where(z.abs() > 1e-10, z, 1.)
    first_limit = pixels.new_tensor([reference.width - 1, reference.height - 1])
    second_limit = pixels.new_tensor([target.width - 1, target.height - 1])
    valid = (nonzero & ((pixels > 1.5) & (pixels < first_limit - 1.5)).all(-1)
             & ((projected > 1.5) & (projected < second_limit - 1.5)).flatten(1).all(dim=1)
             & (z.abs() > 1e-10).flatten(1).all(dim=1))
    a = sample_image(first, xy + .5, padding="border").squeeze(-1)
    b = sample_image(second, projected + .5, padding="border").squeeze(-1)
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    va, vb = a.square().sum(-1), b.square().sum(-1)
    cc = (a * b).sum(-1).square() / (va * vb + 1e-8)
    valid = valid & (va > 5e-6) & (vb > 5e-6)
    return torch.where(valid, cc, 0.), valid


def _cuda_correlation(depth, normals, pixels, reference, target, relative, first, second):
    import numpy as np
    from .native_kernels import _launch

    K, L = centered_intrinsics(reference).contiguous(), centered_intrinsics(target).contiguous()
    if depth.dtype != torch.float32 or any(t.dtype != depth.dtype for t in
            (normals, pixels, relative, K, L, first, second)):
        raise ValueError("GGGS patch fusion needs float32 views")
    rays = F.pad((pixels - K[:2, 2])/K.diag()[:2], (0, 1), value=1.)
    distance = (rays*normals).sum(-1)*depth
    usable = distance.abs() > 1.e-10
    plane = normals / torch.where(usable, distance, 1.)[:, None]
    data = plane.new_zeros((len(depth), 5))
    _launch("stochastic_ncc", len(depth), plane, plane.contiguous(), pixels.contiguous(),
            np.int32(len(depth)), first.contiguous(), second.contiguous(), K, L, relative.contiguous(),
            np.int32(reference.width), np.int32(reference.height), np.int32(target.width), np.int32(target.height),
            data, templated=False)
    valid = usable & data[:, 1].bool()
    score = data[:, 0]+((plane-plane.detach())*data[:, 2:]).sum(-1)
    return torch.where(valid, score, 0.), valid


def gggs_multiview_losses(pipeline, sample, output, step):
    cfg = pipeline.config.loss
    if cfg.multiview <= 0 or step + 1 < cfg.geometric_start:
        return {}
    neighbors = surface_neighbors(pipeline.data, sample["index"])
    if not neighbors:
        return {}
    other = pipeline.data.sample(random.choice(neighbors), pipeline.model.device)
    source, target = sample["camera"], other["camera"]
    K = centered_intrinsics(source)
    depth = output.median_depth[..., 0]
    y, x = torch.meshgrid(torch.arange(source.height, device=depth.device, dtype=depth.dtype),
                          torch.arange(source.width, device=depth.device, dtype=depth.dtype), indexing="ij")
    pixels = torch.stack((x, y), -1)
    point = (F.pad(pixels, (0, 1), value=1.) @ torch.linalg.inv(K).T) * depth[..., None]
    relative = target.world_to_camera @ source.camera_to_world
    rotation, offset = relative[:3, :3], relative[:3, 3]
    projected = point @ rotation.T + offset
    if pipeline.config.render.fused_rasterizer:
        from ..providers.torch.gaussian.stochastic_raster import query_stochastic

        sampled, inside = query_stochastic(pipeline.gaussian_view(), target, projected,
                                          fused_projection=pipeline.config.render.fused_projection)
    else:
        sampled, inside = sample_solid(pipeline.gaussian_view(), target, projected,
                                      pipeline.config.render.tile_event_budget)
    back = (sampled - offset) @ rotation
    projection = back @ K.T
    back_uv = projection[..., :2] / projection[..., 2:].clamp_min(1e-7)
    error = F.pairwise_distance(back_uv, pixels)
    valid = inside & (sampled[..., 2] > .2) & (back[..., 2] > .2) & (depth > 0) & (error < cfg.multiview_pixel_threshold)
    if not valid.any():
        return {}
    weights = (-error[valid].detach()).exp()
    terms = {"multiview_geometry": cfg.multiview * cfg.multiview_geometry * (weights * error[valid]).mean()}
    if cfg.multiview_photometric:
        rgb_to_gray = depth.new_tensor([.299, .587, .114])
        first = (sample["image"] @ rgb_to_gray).unsqueeze(-1)
        second = (other["image"] @ rgb_to_gray).unsqueeze(-1)
        depths, normals, xy = depth[valid], F.normalize(output.normals[valid], dim=-1), pixels[valid]
        if pipeline.config.render.fused_rasterizer:
            cc, valid_patch = _cuda_correlation(depths, normals, xy, source, target, relative, first, second)
            errors = (1 - cc).clamp(0, 2)
            keep = valid_patch & (errors < .9)
        else:
            errors, masks = [], []
            for ids in torch.arange(len(depths), device=depth.device).split(4096):
                cc, keep = patch_correlation(depths[ids], normals[ids], xy[ids], source, target,
                                             relative, first, second)
                errors.append((1 - cc).clamp(0, 2))
                masks.append(keep)
            errors = torch.cat(errors)
            keep = torch.cat(masks) & (errors < .9)
        if keep.any():
            terms["multiview_photometric"] = cfg.multiview * cfg.multiview_photometric * (weights[keep] * errors[keep]).mean()
    return terms
