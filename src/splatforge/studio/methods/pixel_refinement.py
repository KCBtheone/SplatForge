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



def _dtu_span(cameras):
    """Median camera distance after aligning the average up vector."""
    poses = torch.stack([c.camera_to_world for c in cameras]).double()
    up = -poses[:, :3, 1].mean(0)
    if up.norm() < 1.e-10:
        raise ValueError("PAGaS DTU requires a consistent world up axis")
    up = F.normalize(up, dim=0)
    aligned = poses.new_tensor([0., -1., 0.])
    v = torch.linalg.cross(up, aligned)
    cross = torch.linalg.cross(v.expand(3, -1), torch.eye(3, dtype=poses.dtype, device=poses.device), dim=1).T
    eye = torch.eye(3, dtype=poses.dtype, device=poses.device)
    if up @ aligned > -1. + 1.e-10:
        rotation = eye + cross + cross @ cross / (1. + up @ aligned)
    else:
        rotation = poses.new_tensor([-1., -1., 1.]).diag()
    origin = poses[:, :3, 3] @ rotation.T
    axis = poses[:, :3, 2] @ rotation.T
    closest = origin - axis * (origin*axis).sum(1, keepdim=True)
    radius = (origin - closest.quantile(.5, dim=0)).norm(dim=1).quantile(.5)
    if radius <= 0:
        raise ValueError("PAGaS DTU cameras have zero baseline")
    return float(radius)


def _pyramid_view(view, factor):
    cam, image, depth, mask = view
    k = cam.K.clone()
    if factor == 2:
        if cam.width % 2 or cam.height % 2:
            raise ValueError("PAGaS DTU expects even image dimensions")
        k[:2] *= .5
        # Match the 5-tap pyramid filter, including uint8 rounding.
        w = image.new_tensor([1., 4., 6., 4., 1.])
        kernel = torch.outer(w, w).expand(4, 1, 5, 5).contiguous()
        source = torch.cat((image, mask[..., None].to(image)), -1)
        x = F.pad((source*255).round().permute(2, 0, 1)[None], (2, 2, 2, 2), mode="reflect")
        half = F.conv2d(x, kernel, stride=2, groups=4)[0].permute(1, 2, 0)
        half = ((half + 128) / 256).floor()
        image = half[..., :3] / 255
        depth = F.avg_pool2d(torch.stack((depth, (depth > 0).float())), 2)
        depth = depth[0] / depth[1].clamp_min(.25)
        mask = (half[..., 3] >= 128) & (depth > 0)
    return cam, k, image*mask[..., None], depth, mask


def _lift_depth(z):
    # Interpolate depth itself, renormalizing the support near holes.
    layers = torch.stack((z, (z>0).to(z)))
    dense = F.interpolate(layers[None], scale_factor=2, mode="nearest")
    local = F.avg_pool2d(F.pad(dense, (1, 0, 1, 0), mode="replicate"), 2, 1)[0]
    return local[0] / local[1].clamp_min(.25)


def _dtu_transforms(camera, rays, k, observations):
    relative, views = [], []
    width = .5 / (rays.norm(dim=1)*(k[0, 0]*k[1, 1]).sqrt())
    for i, (cam, intrinsics, _, _) in enumerate(observations):
        pose = (cam.world_to_camera @ camera.camera_to_world if i else
                torch.eye(4, device=k.device, dtype=k.dtype))
        r = rays @ pose[:3, :3].T
        relative.append(torch.cat((r, width[:, None]), 1))
        views.append(torch.cat((intrinsics[[0, 1, 0, 1], [0, 1, 2, 2]], pose[:3, 3])))
    return torch.stack(relative), torch.stack(views)


def _dtu_photo(output, targets, weights):
    from ...providers.torch.gaussian.bound_ewa import _PhotoSSIM

    pred = output[..., :3]
    l1 = ((pred-targets).abs().mean(-1) * output[..., 3] * weights).mean()
    ssim = torch.stack([_PhotoSSIM.apply(a, b, True) for a, b in zip(pred, targets)]).mean()
    return .8*l1 + .2*ssim


def _refine_dtu(views, steps, span, native_cuda):
    from ..native_kernels import depth_blend

    estimate = None
    for factor in (2, 1):
        level = [_pyramid_view(view, factor) for view in views]
        camera, k, image, prior, mask = level[0]
        h, w = prior.shape
        if not mask.any() or min(h, w) < 11 or any(v[3].shape != prior.shape for v in level):
            raise ValueError("PAGaS DTU needs nonempty aligned views of equal size")
        rays = pixel_rays(k, width=w, height=h)[mask]
        color = image[mask]
        band = float((prior.max()-prior[prior>0].min())/20.)
        # Build fixed support from the input depth at this level.
        w2c = camera.world_to_camera
        world = (rays * prior[mask][:, None] - w2c[:3, 3]) @ w2c[:3, :3]
        observations, overlap = [], False
        for index, (cam, intrinsics, truth, _, valid) in enumerate(level):
            weights = _texture_weights(truth, valid)
            if index:
                support = _context_support(world, cam, intrinsics, (h, w))
                overlap |= bool((valid & support).any())
                truth = truth*support[..., None]
            observations.append((cam, intrinsics, truth, weights))
        if not overlap:
            raise ValueError(f"No overlapping supervised depth pixels for {camera.name}")
        if native_cuda:
            relative, transforms = _dtu_transforms(camera, rays, k, observations)
            targets = torch.stack([o[2] for o in observations])
            weights = torch.stack([o[3] for o in observations])
        initial = prior if estimate is None else _lift_depth(estimate)
        variable = (initial[mask]/span).requires_grad_()
        opt = torch.optim.Adam([variable], lr=1.e-5)
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10)
        for step in range(steps):
            if opt.param_groups[0]["lr"] < 1.e-7:
                break
            # A fine pixel without a valid coarse neighbor has no surface.
            # Retain zero so fusion does not add a point at the camera.
            z = (variable*span).clamp_min(0.)
            if native_cuda:
                rgba = depth_blend(z, relative, transforms, color, (h, w), band)
                loss = _dtu_photo(rgba, targets, weights)
            else:
                world = (rays * z[:, None] - w2c[:3, 3]) @ w2c[:3, :3]
                sigma = z / (2 * rays.norm(dim=1) * (k[0, 0]*k[1, 1]).sqrt())
                loss = 0.
                for cam, intrinsics, truth, weight in observations:
                    pred, _, coverage = splat_pixels(
                        world, color, cam, intrinsics, (h, w), 1.42,
                        world_sigma=sigma, depth_band=band,
                    )
                    loss = loss + _photo_loss(pred*coverage[..., None], truth, coverage, weight)
                loss = loss / len(observations)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if not (torch.isfinite(loss) & variable.grad.isfinite().all()):
                raise FloatingPointError("Nonfinite PAGaS depth update")
            opt.step()
            schedule.step(loss.detach())
        # The DTU code exports the most recent rendered depth, before the
        # final Adam step, and passes that same map to the next level.
        estimate = torch.zeros_like(prior).masked_scatter_(mask, z.detach())
    return estimate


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


def _fusion_depth(path, frame):
    from PIL import ImageFilter

    with np.load(path, allow_pickle=False) as saved:
        depth = np.ascontiguousarray(saved["arr_0"], dtype=np.float32)
    if depth.shape != (frame.camera.height, frame.camera.width):
        raise ValueError(f"COLMAP camera dimensions do not match {frame.camera.name}")
    # A 5 by 5 minimum on a binary image erodes the input raycast silhouette.
    if frame.mask:
        with Image.open(frame.mask) as mask:
            if mask.size != (frame.camera.width, frame.camera.height):
                raise ValueError(f"Mask dimensions do not match {frame.camera.name}")
            interior = mask.convert("L").filter(ImageFilter.MinFilter(5))
        depth[np.asarray(interior) == 0] = 0
    depth[:10] = depth[-10:] = 0
    depth[:, :10] = depth[:, -10:] = 0
    depth[depth >= 3.] = 0
    return depth


def fuse_dtu_depths(data, result, targets, path):
    """Fuse native camera-z predictions using the scan24 DTU TSDF recipe."""
    import open3d as o3d

    frames = parse_colmap(Path(data.source), DataConfig(masks=data.masks_folder)).frames
    by_name = {frame.camera.name: frame for frame in frames}
    if len(set(targets)) != len(targets) or not set(targets).issubset(by_name):
        raise ValueError("PAGaS fusion needs unique target names present in COLMAP")
    tsdf = o3d.pipelines.integration
    volume = tsdf.ScalableTSDFVolume(voxel_length=.001, sdf_trunc=.005,
                                     color_type=tsdf.TSDFVolumeColorType.RGB8)
    # Depth filenames use view-plan indices, not COLMAP image IDs.
    for index, name in enumerate(targets):
        frame = by_name[name]
        camera = frame.camera
        z = _fusion_depth(result / "depth" / f"{index:06d}.npz", frame)
        with Image.open(frame.image) as image:
            rgb = np.asarray(image.convert("RGB"))
        pair = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb), o3d.geometry.Image(z), depth_scale=1., depth_trunc=3.,
            convert_rgb_to_intensity=False,
        )
        k = camera.K.numpy()
        calibration = o3d.camera.PinholeCameraIntrinsic(
            camera.width, camera.height, k[0, 0], k[1, 1], k[0, 2] - .5, k[1, 2] - .5,
        )
        volume.integrate(pair, calibration, camera.world_to_camera.double().numpy())
    mesh = volume.extract_triangle_mesh()
    del volume
    components, counts, _ = mesh.cluster_connected_triangles()
    if not len(counts) or max(counts) < 50:
        raise ValueError("PAGaS fusion has no connected surface with at least 50 faces")
    mesh.remove_triangles_by_mask(np.asarray(counts)[np.asarray(components)] < max(counts))
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    if not len(mesh.triangles) or not np.isfinite(np.asarray(mesh.vertices)).all():
        raise ValueError("PAGaS fusion produced invalid geometry")
    if not o3d.io.write_triangle_mesh(str(path), mesh):
        raise OSError(f"Unable to write PAGaS mesh to {path}")
    return dict(exporter="pagas-dtu-tsdf", path=str(path), views=len(targets),
                vertices=len(mesh.vertices), faces=len(mesh.triangles),
                voxel_size=.001, truncation=.005, depth_max=3.)


def refine(config, result):
    from .pagas import _saved_view

    scene = Path(config.data.source)
    frames = parse_colmap(scene, DataConfig(masks=config.data.masks_folder)).frames
    by_name = {f.camera.name: f for f in frames}
    cameras = [frame.camera for frame in frames]
    world_span = _dtu_span(cameras) if config.data.pagas_dtu else _camera_span(cameras)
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
        if config.data.pagas_dtu:
            estimate = _refine_dtu(views, config.train.steps, world_span, config.render.native_cuda)
        else:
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
            # Fusion tools that read the first NPZ member expect a 2D map.
            # NumPy puts named arrays before any positional arrays.
            np.savez_compressed(
                handle,
                arr_0=estimate.detach().cpu().numpy(),
                image_size=(camera.height, camera.width),
            )
        temp.replace(output)
