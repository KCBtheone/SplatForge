"""Pixel-aligned depth refinement by differentiable Gaussian forward splatting."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ..config import DataConfig
from ..data import parse_colmap
from ..native_kernels import pixel_composite
from ...providers.torch.gaussian.reference import pixel_rays


def splat_pixels(
    points, colors, camera, K, size, radius, *, world_sigma=None, depth_band=None,
    native_cuda=False,
):
    """Compact image-space Gaussians with per-pixel front-to-back compositing."""
    if native_cuda and not points.is_cuda:
        raise ValueError("PAGaS CUDA compositing requires CUDA points")
    h, w = size
    xyz = points @ camera.world_to_camera[:3, :3].T + camera.world_to_camera[:3, 3]
    z = xyz[:, 2]
    uv = (xyz @ K.T)[:, :2] / z.clamp_min(1e-6)[:, None] - 0.5
    if radius <= 0:
        raise ValueError("Gaussian footprint radius must be positive")
    from math import ceil

    cutoff = 3 * radius if world_sigma is None else radius
    bound = ceil(cutoff)
    axis = torch.arange(-bound, bound + 1, device=z.device)
    offsets = torch.cartesian_prod(axis, axis)
    pixels = uv.detach().round().long()[:, None] + offsets
    x, y = pixels.unbind(-1)
    delta = uv[:, None] - pixels
    d2 = delta.square().sum(-1)
    if world_sigma is None:
        alpha = 0.98 * torch.exp(-0.5 * d2 / radius**2)
    else:
        # Project each isotropic world-space Gaussian through its destination
        # camera Jacobian. The determinant ratio preserves integrated opacity
        # after adding pixel blur to both axes of the projected ellipse.
        safe_z = torch.where(z > 1e-5, z, 1.0)
        tx, ty = (xyz[:, :2] / safe_z[:, None]).unbind(-1)
        s2 = (world_sigma / safe_z).square()
        a = s2 * K[0, 0].square() * (1 + tx.square())
        b = s2 * K[0, 0] * K[1, 1] * tx * ty
        c = s2 * K[1, 1].square() * (1 + ty.square())
        raw_det = (
            s2.square() * (K[0, 0] * K[1, 1]).square() * (1 + tx.square() + ty.square())
        )
        a, c = a + 0.3, c + 0.3
        determinant = raw_det + 0.3 * (a + c - 0.3)
        dx, dy = delta.unbind(-1)
        exponent = (
            c[:, None] * dx.square()
            - 2 * b[:, None] * dx * dy
            + a[:, None] * dy.square()
        ) / determinant[:, None]
        alpha = (raw_det / determinant).clamp_min(1e-12).sqrt()[:, None] * torch.exp(
            -0.5 * exponent.clamp_min(0.0)
        )
    alpha = alpha.clamp(max=0.999)
    valid = (
        (z[:, None] > 1e-5)
        & (x >= 0)
        & (x < w)
        & (y >= 0)
        & (y < h)
        & (d2 <= cutoff**2)
        & (alpha >= 1 / 255)
    )
    if depth_band is not None:
        with torch.no_grad():
            ids, kernel = valid.nonzero(as_tuple=True)
            index = y[ids, kernel] * w + x[ids, kernel]
            front = z.new_full((h * w,), float("inf")).scatter_reduce_(
                0, index, z[ids], reduce="amin"
            )
            valid[ids, kernel] &= z[ids] <= front[index] + depth_band
    ids, kernel = valid.nonzero(as_tuple=True)
    rgb = colors.new_zeros((h * w, 3)) + points.sum() * 0
    weight = rgb[:, :1] * 0
    depth = weight.clone()
    if len(ids):
        px = y[ids, kernel] * w + x[ids, kernel]
        by_depth = z[ids].argsort(stable=True)
        order = by_depth[px[by_depth].argsort(stable=True)]
        ids, px = ids[order], px[order]
        a = alpha[valid][order]
        if native_cuda:
            rgb, weight, depth = pixel_composite(px, a, colors[ids], z[ids], h * w)
        else:
            starts = torch.ones_like(px, dtype=torch.bool)
            starts[1:] = px[1:] != px[:-1]
            # The log-vacancy prefix uses double precision across pixel segments.
            logt = F.pad(torch.log1p(-a).double().cumsum(0)[:-1], (1, 0))
            t = (logt - logt[starts][starts.long().cumsum(0) - 1]).exp().to(a)
            weighted = (a * t)[:, None]
            rgb = rgb.index_add(0, px, weighted * colors[ids])
            weight = weight.index_add(0, px, weighted)
            depth = depth.index_add(0, px, weighted * z[ids, None])
    return tuple(
        (v / weight.clamp_min(1e-6)).reshape(h, w, -1) for v in (rgb, depth)
    ) + (weight.reshape(h, w),)


def _resize(value, size, mode):
    return F.interpolate(
        value.permute(2, 0, 1)[None],
        size=size,
        mode=mode,
        **({"align_corners": False} if mode == "bilinear" else {}),
    )[0].permute(1, 2, 0)


def _load_view(frame, config, scene, device):
    with Image.open(frame.image) as image:
        rgb = (
            torch.from_numpy(np.asarray(image.convert("RGB")).copy()).to(device).float()
            / 255
        )
    name = Path(frame.camera.name)
    with np.load(
        scene / config.depth_folder / name.with_suffix(".npz"), allow_pickle=False
    ) as data:
        depth = torch.tensor(data["arr_0"], device=device, dtype=rgb.dtype)
    if depth.shape != rgb.shape[:2]:
        raise ValueError(f"Depth dimensions do not match {name}")
    if depth.shape != (frame.camera.height, frame.camera.width):
        raise ValueError(f"COLMAP camera dimensions do not match {name}")
    valid = torch.isfinite(depth) & (depth > 0)
    if frame.mask:
        with Image.open(frame.mask) as image:
            mask = torch.from_numpy(np.asarray(image.convert("L")).copy()).to(device)
        if mask.shape != depth.shape:
            raise ValueError(f"Mask dimensions do not match {name}")
        valid &= mask > 0
    return frame.camera.to(device), rgb, torch.where(valid, depth, 0.0), valid


def _camera_span(cameras):
    origins = torch.stack([camera.origin for camera in cameras])
    axes = torch.stack([camera.camera_to_world[:3, 2] for camera in cameras])
    focus = (
        (origins - axes * (origins * axes).sum(-1, keepdim=True)).median(dim=0).values
    )
    span = (origins - focus).norm(dim=-1).median()
    return float(span) if span > 1e-6 else 1.0


def _context_support(world, camera, intrinsics, size):
    """Pixels reached by the fixed source depth, using the four projection neighbours."""
    h, w = size
    xyz = world @ camera.world_to_camera[:3, :3].T + camera.world_to_camera[:3, 3]
    pixels = xyz[xyz[:, 2] > 0] @ intrinsics.T
    uv = pixels[:, :2] / pixels[:, 2:]
    support = torch.zeros((h, w), device=world.device, dtype=torch.bool)
    for x in (uv[:, 0].floor().long(), uv[:, 0].ceil().long()):
        for y in (uv[:, 1].floor().long(), uv[:, 1].ceil().long()):
            inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
            support[y[inside], x[inside]] = True
    return support


def _texture_weights(image, mask):
    horizontal = F.pad((image[:, 1:] - image[:, :-1]).abs().mean(-1), (0, 1))
    vertical = F.pad((image[1:] - image[:-1]).abs().mean(-1), (0, 0, 0, 1))
    texture = ((torch.maximum(horizontal, vertical) - 0.02) / 0.08).clamp(0, 1)
    padded = F.pad(mask.float()[None, None], (2, 2, 2, 2), value=0)
    interior = F.max_pool2d(1 - padded, kernel_size=5, stride=1)[0, 0] == 0
    return torch.where(interior, texture, 1.0)


def _photo_loss(prediction, image, alpha, weights):
    residual = (prediction - image).abs().mean(-1)
    l1 = (residual * alpha * weights).mean()
    # PAGaS uses the valid window of a Gaussian-weighted 11-pixel SSIM map.
    # Reduce the window on small pyramid levels that contain fewer pixels.
    k = min(11, image.shape[0], image.shape[1])
    k -= (k + 1) % 2
    axis = torch.arange(k, device=image.device, dtype=image.dtype) - k // 2
    kernel = torch.softmax(-axis.square() / 4.5, dim=0)
    kernel = torch.outer(kernel, kernel)[None, None].expand(3, 1, k, k).contiguous()
    a, b = [v.permute(2, 0, 1).contiguous()[None] for v in (prediction, image)]

    def pool(v):
        return F.conv2d(v, kernel, groups=3)

    ma, mb = pool(a), pool(b)
    numerator = (2 * ma * mb + 0.01**2) * (2 * (pool(a * b) - ma * mb) + 0.03**2)
    denominator = (ma.square() + mb.square() + 0.01**2) * (
        pool(a.square() + b.square()) - ma.square() - mb.square() + 0.03**2
    )
    return 0.8 * l1 + 0.2 * (1 - (numerator / denominator.clamp_min(1e-12)).mean())


def refine_view(target, contexts, steps, factors, world_span=None, *, native_cuda=False):
    camera, image, prior, valid = target
    if not valid.any():
        raise ValueError(f"No valid initial depth in {camera.name}")
    estimate = prior
    supervised = False
    if world_span is None:
        world_span = _camera_span([camera, *(ctx[0] for ctx in contexts)])
    depth_band = (prior[valid].max() - prior[valid].min()) / 100
    for factor in factors:
        size = tuple(max(1, n // factor) for n in prior.shape)
        sampled = _resize(estimate[..., None], size, "nearest")[..., 0]
        mask = _resize(valid[..., None].float(), size, "nearest")[..., 0].bool()
        if not mask.any():
            continue
        rgb = _resize(image, size, "bilinear")[mask]
        K = camera.K.clone()
        K[:2] *= K.new_tensor([size[1] / camera.width, size[0] / camera.height])[
            :, None
        ]
        rays = pixel_rays(K, width=size[1], height=size[0])[mask]
        base = sampled[mask]
        w2c = camera.world_to_camera
        initial = _resize(prior[..., None], size, "nearest")[..., 0][mask]
        initial_world = (rays * initial[:, None] - w2c[:3, 3]) @ w2c[:3, :3]
        observations = []
        for index, (ctx, truth, _, ctx_mask) in enumerate((target, *contexts)):
            sz = (max(1, ctx.height // factor), max(1, ctx.width // factor))
            intrinsics = ctx.K.clone()
            intrinsics[:2] *= K.new_tensor([sz[1] / ctx.width, sz[0] / ctx.height])[:, None]
            ctx_valid = _resize(ctx_mask[..., None].float(), sz, "nearest")[..., 0].bool()
            target_rgb = _resize(truth, sz, "bilinear") * ctx_valid[..., None]
            weights = _texture_weights(target_rgb, ctx_valid)
            if index:
                support = _context_support(initial_world, ctx, intrinsics, sz)
                supervised |= bool((support & ctx_valid).any())
                target_rgb = target_rgb * support[..., None]
            observations.append((ctx, sz, intrinsics, target_rgb, weights))
        change = torch.zeros_like(base, requires_grad=True)
        optimizer = torch.optim.Adam([change], lr=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)
        for step in range(steps):
            z = (base + change * world_span).clamp_min(1e-7)
            pts = rays * z[:, None]
            world = (pts - w2c[:3, 3]) @ w2c[:3, :3]
            loss = change.sum() * 0.0
            sigma = z / (2 * rays.norm(dim=-1) * (K[0, 0] * K[1, 1]).sqrt())
            for ctx, sz, intrinsics, target_rgb, weights in observations:
                pred, _, coverage = splat_pixels(
                    world,
                    rgb,
                    ctx,
                    intrinsics,
                    sz,
                    1.42,
                    world_sigma=sigma,
                    depth_band=depth_band,
                    native_cuda=native_cuda,
                )
                loss = loss + _photo_loss(
                    pred * coverage[..., None], target_rgb, coverage, weights
                ) / len(observations)
            optimizer.zero_grad()
            loss.backward()
            if not torch.isfinite(loss) or not torch.isfinite(change.grad).all():
                raise FloatingPointError("Invalid pixel-depth gradient")
            optimizer.step()
            scheduler.step(loss.detach())
        correction = torch.zeros_like(sampled).masked_scatter(
            mask, change.detach() * world_span
        )
        estimate = torch.where(
            valid,
            (
                estimate
                + _resize(correction[..., None], prior.shape, "bilinear")[..., 0]
            ).clamp_min(1e-7),
            0.0,
        )
    if not supervised:
        raise ValueError(f"No overlapping supervised depth pixels for {camera.name}")
    if not torch.isfinite(estimate).all():
        raise FloatingPointError("Refined pixel depths are nonfinite")
    return estimate


def refine(config, result):
    from .pagas import _saved_view

    scene = Path(config.data.source)
    frames = parse_colmap(scene, DataConfig(masks=config.data.masks_folder)).frames
    by_name = {f.camera.name: f for f in frames}
    world_span = _camera_span([frame.camera for frame in frames])
    plan = scene / "views.cfg"
    if plan.is_file():
        lines = plan.read_text(encoding="utf-8").splitlines()
        if len(lines) % 2:
            raise ValueError("views.cfg must pair each target with its context row")
        pairs = [
            (a.strip(), [v.strip() for v in b.split(",") if v.strip()])
            for a, b in zip(lines[::2], lines[1::2])
        ]
    else:
        pairs = [
            (
                name,
                sorted(
                    (n for n in by_name if n != name),
                    key=lambda n: float(
                        (by_name[n].camera.origin - frame.camera.origin).norm()
                    ),
                ),
            )
            for name, frame in by_name.items()
        ]
    if set(a for a, _ in pairs) != set(by_name) or len(pairs) != len(by_name):
        raise ValueError("Target views must match the COLMAP cameras")
    for name, neighbours in pairs:
        if (
            not neighbours
            or len(set(neighbours)) != len(neighbours)
            or any(n == name or n not in by_name for n in neighbours)
        ):
            raise ValueError(f"Invalid context views for {name}")
    selected = config.data.target_view
    if selected is not None and selected >= len(pairs):
        raise ValueError("target_view exceeds camera count")
    directory = result / "depth"
    directory.mkdir(parents=True, exist_ok=True)
    listing = "".join(a + "\n" + ", ".join(b) + "\n" for a, b in pairs)
    target_plan = result / "views.cfg"
    if target_plan.exists() and target_plan.read_text(encoding="utf-8") != listing:
        raise ValueError("PAGaS target or context order differs from the saved run")
    if not target_plan.exists():
        temporary = target_plan.with_suffix(".tmp")
        temporary.write_text(listing, encoding="utf-8")
        temporary.replace(target_plan)
    for i in [selected] if selected is not None else range(len(pairs)):
        name, neighbours = pairs[i]
        camera = by_name[name].camera
        if _saved_view(result, i, (camera.height, camera.width)):
            continue
        views = [
            _load_view(by_name[n], config.data, scene, config.train.device)
            for n in [name, *neighbours[: config.data.context_views]]
        ]
        estimate = refine_view(
            views[0],
            views[1:],
            config.train.steps,
            config.data.scale_factors,
            world_span,
            native_cuda=config.render.native_cuda,
        )
        output = directory / f"{i:06d}.npz"
        temp = output.with_suffix(".tmp")
        with temp.open("wb") as handle:
            np.savez_compressed(
                handle,
                estimate.detach().cpu().numpy(),
                image_size=(camera.height, camera.width),
            )
        temp.replace(output)
