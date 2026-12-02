"""Photometric, depth and multi-view training objectives."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@lru_cache(maxsize=8)
def ssim_window(device, dtype):
    x = torch.arange(-5, 6, device=device, dtype=dtype)
    density = torch.softmax(-0.5 * (x / 1.5).square(), dim=0)
    return torch.outer(density, density).expand(3, 1, 11, 11).contiguous()


def ssim(first, second):
    kernel = ssim_window(first.device, first.dtype)

    def local(value):
        return F.conv2d(value.unsqueeze(0), kernel, padding=5, groups=3)

    x, y = local(first), local(second)
    var_x, var_y = local(first.square()) - x.square(), local(second.square()) - y.square()
    covariance = local(first * second) - x * y
    score = (2 * x * y + 0.0001) * (2 * covariance + 0.0009)
    return (score / ((x.square() + y.square() + 0.0001) * (var_x + var_y + 0.0009))).mean()


def photo_loss(prediction, target, appearance, apply_exposure, weight):
    structural_error = 1 - ssim(prediction, target)
    if apply_exposure and float(structural_error.detach()) < 0.5:
        gain, bias = appearance
        absolute_error = (gain.exp() * prediction + bias - target).abs().mean()
        structural_error = 1 - ssim(gain.detach().exp() * prediction + bias.detach(), target)
    else:
        absolute_error = (prediction - target).abs().mean()
    return weight * structural_error + (1 - weight) * absolute_error


@torch.no_grad()
def normal_weights(rgb):
    vertical = (rgb[:, 2:, 1:-1] - rgb[:, :-2, 1:-1]).abs().mean(dim=0)
    horizontal = (rgb[:, 1:-1, 2:] - rgb[:, 1:-1, :-2]).abs().mean(dim=0)
    strength = torch.maximum(vertical, horizontal)
    contrast = (strength - strength.amin()) / (strength.amax() - strength.amin()).clamp_min(1e-12)
    return F.pad((1 - contrast).square(), (1, 1, 1, 1))


def _pixel_projection(points, view):
    x, y, z = points.unbind(-1)
    z = torch.where(z > 0.001, z, 0.001)
    return torch.stack((x * view.fx / z + view.width / 2, y * view.fy / z + view.height / 2), dim=1), z


def _sample_image(image, positions, width, height, padding="zeros"):
    units = positions.new_tensor([(width - 1) * 0.5, (height - 1) * 0.5])
    grid = (positions / units - 1).reshape(1, -1, 1, 2)
    return F.grid_sample(image[None, None], grid, padding_mode=padding, align_corners=True).reshape(positions.shape[:-1])


def _roundtrip(source, target, first, second):
    pixels, rays = source.pixels()
    world = ((first[..., None] * rays).reshape(-1, 3) - source.translation) @ source.rotation
    near = world @ target.rotation.T + target.translation
    xy, z = _pixel_projection(near, target)
    mask = ((xy[:, 0] > 0) & (xy[:, 0] < target.width)
            & (xy[:, 1] > 0) & (xy[:, 1] < target.height) & (z > 0.1))
    sample = _sample_image(second, xy, target.width, target.height, "border")
    near_ray = torch.cat((near[:, :2] / z[:, None], torch.ones_like(z[:, None])), dim=1)
    world = (sample[:, None] * near_ray - target.translation) @ target.rotation
    back, _ = _pixel_projection(world @ source.rotation.T + source.translation, source)
    return back - pixels.reshape(-1, 2), mask


@lru_cache(maxsize=1024)
def _camera_packet(view):
    return torch.cat((view.rotation.flatten(), view.translation, view.rotation.T.flatten(), view.translation,
                      view.rotation.new_tensor([view.fx, view.fy, view.width / 2, view.height / 2])))


def roundtrip(source, target, first, second, *, accelerated):
    if accelerated:
        from .fast_supervision import _NativeResidualGradient

        with torch.no_grad():
            residual, mask = _roundtrip(source, target, first, second)
        residual = _NativeResidualGradient.apply(
            residual, first.contiguous(), second.contiguous(), _camera_packet(source), _camera_packet(target),
        )
        return residual, mask
    return _roundtrip(source, target, first, second)


@lru_cache(maxsize=8)
def _patch_offsets(radius, device):
    xs = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    y, x = torch.meshgrid(xs, xs, indexing="ij")
    return torch.stack((x.flatten(), y.flatten()), dim=1)


@lru_cache(maxsize=16)
def _lncc_window(side, device):
    return torch.ones((1, 1, side, side), device=device)


def patch_error(first, second, side):
    # Only the center response of the patch-sized box convolution is used.
    kernel = _lncc_window(side, first.device)

    def integral(values):
        return F.conv2d(values.reshape(-1, 1, side, side), kernel).flatten()

    first_sum, second_sum = integral(first), integral(second)
    first_mean, second_mean = first_sum / (side * side), second_sum / (side * side)
    covariance = integral(first * second) - second_mean * first_sum
    variance = (integral(first.square()) - first_mean * first_sum) * (
        integral(second.square()) - second_mean * second_sum
    )
    return (1 - covariance.square() / (variance + 1e-8)).clamp(0, 2)


def _patch_cost(pixels, normals, distances, source, target, gray_source, gray_target, recipe, accelerated):
    positions = pixels[:, None] / recipe.ncc_scale + _patch_offsets(recipe.patch_radius, pixels.device)[None]
    relative_rotation = target.rotation @ source.rotation.T
    relative_translation = target.translation - relative_rotation @ source.translation
    warp = relative_rotation - relative_translation[None, :, None] * normals[:, None] / distances[:, None, None]
    warp = target.intrinsic(recipe.ncc_scale) @ warp @ torch.linalg.inv(source.intrinsic(recipe.ncc_scale))
    height, width = gray_source.shape
    if accelerated:
        from .fast_supervision import sample, sample_reference

        first = sample_reference(positions, gray_source)
        second = sample(warp, positions, gray_target, width, height)
    else:
        first = _sample_image(gray_source, positions, width, height)
        homogeneous = F.pad(positions, (0, 1), value=1) @ warp.transpose(1, 2)
        target_xy = homogeneous[..., :2] / (homogeneous[..., 2:] + 1e-10)
        second = _sample_image(gray_target, target_xy, width, height)
    return patch_error(first, second, 2 * recipe.patch_radius + 1)


def multi_view_loss(output, neighbor_output, source, target, cache, recipe, iteration, rng, *, accelerated):
    residual, valid = roundtrip(source, target, output.depth, neighbor_output.depth, accelerated=accelerated)
    error = torch.linalg.vector_norm(residual, dim=1)
    rows = torch.where(valid & (error.detach() < recipe.reprojection_cutoff))[0]
    if rows.numel() == 0:
        return output.depth.new_zeros(())
    error = error[rows]
    weights = error.detach().exp().reciprocal()
    geometric = recipe.reprojection_weight * (weights * error).mean()
    dense = recipe.dense_patch_interval > 0 and iteration % recipe.dense_patch_interval == 0
    if not dense and rows.numel() > recipe.patch_samples:
        sampled = torch.randperm(rows.numel(), generator=rng, device=rows.device)[:recipe.patch_samples]
        rows, weights = rows[sampled], weights[sampled]
    pixels = source.pixels()[0].reshape(-1, 2)[rows]
    normals = output.normals.permute(1, 2, 0).reshape(-1, 3)[rows]
    distances = output.distance.flatten()[rows].clamp_min(1e-6)
    gray_source, gray_target = cache.get(source, "gray"), cache.get(target, "gray")

    def evaluate(positions, n, d):
        return _patch_cost(positions, n, d, source, target, gray_source, gray_target,
                           recipe, accelerated and not dense)

    if dense:
        values = []
        for start in range(0, rows.numel(), 8192):
            batch = slice(start, start + 8192)
            loss = checkpoint(evaluate, pixels[batch], normals[batch], distances[batch],
                              use_reentrant=False, preserve_rng_state=False)
            values.append((loss * weights[batch])[loss < 0.9])
        accepted = torch.cat(values)
    else:
        loss = evaluate(pixels, normals, distances)
        accepted = (loss * weights)[loss < 0.9]
    return geometric + recipe.ncc_weight * accepted.mean() if accepted.numel() else geometric
