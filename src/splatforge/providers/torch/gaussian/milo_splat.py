"""MILo's RaDe-GS base image, per-view contributions and shared ray replay."""
from functools import lru_cache
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from ...._paths import output_path
from .reference import pixel_rays, rotation_matrix, sh_color
from .tile_binning_cuda import tile_members_cuda


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load

    directory = output_path(Path(os.environ["TORCH_EXTENSIONS_DIR"]) / "milo_splat")
    directory.mkdir(exist_ok=True, parents=True)
    return load(name="sf_milo_splat", sources=[str(Path(__file__).with_suffix(".cu"))],
                build_directory=str(directory), extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3", "--fmad=false"])


def projection(scene, camera, cfg, *, color=True):
    """Factor the two screen axes before forming the conditional depth plane.

    Cross products give the two regression coefficients without subtracting
    nearly equal products of covariance entries on thin splats.
    """
    r = camera.world_to_camera[:3, :3]
    center = scene.means @ r.T + camera.world_to_camera[:3, 3]
    frame = rotation_matrix(scene.quats)
    axes = (frame.transpose(1, 2).reshape(-1, 3) @ r.T).reshape(-1, 3, 3)
    axes = axes.transpose(1, 2) * scene.scales[:, None]
    z = center[:, 2]
    good = z > cfg.near
    inv = torch.where(good, z, torch.ones_like(z)).reciprocal()
    ratio = torch.where(good[:, None], center[:, :2]*inv[:, None], 0.)
    focal = camera.K.diagonal()[:2]
    xy = ratio*focal + camera.K[:2, 2]
    grad = inv[:, None]*focal
    tangent = (axes[:, :2] - ratio[..., None]*axes[:, 2:3])*grad[..., None]
    a, b = tangent.unbind(1)
    direction = F.normalize(center, dim=-1)
    f = (axes*direction[..., None]).sum(1)
    cross = torch.linalg.cross(a, b)
    determinant = cross.square().sum(1)
    dual = cross/determinant.clamp_min(torch.finfo(center.dtype).tiny)[:, None]
    gain = torch.stack(((torch.linalg.cross(f, b)*dual).sum(1),
                        (torch.linalg.cross(a, f)*dual).sum(1)), 1)
    tilt = gain*grad
    normal = F.normalize(torch.cat((tilt, -(tilt*ratio).sum(1, keepdim=True)), 1)-direction, dim=-1)
    aa, bb, ab = a.square().sum(1), b.square().sum(1), (a*b).sum(1)
    smooth = cfg.eps2d
    det = determinant + smooth*(aa+bb+smooth)
    conic = torch.stack((bb+smooth, -ab, aa+smooth), 1)/det[:, None]
    opacity = scene.opacities
    if cfg.antialiased:
        opacity = opacity * (determinant/det).sqrt()
    rgb = (sh_color(scene.sh, scene.means-camera.origin, degree=scene.sh_degree)
           if color else torch.zeros_like(center))
    with torch.no_grad():
        ev = .5*(aa+bb) + smooth + (.25*(aa-bb).square()+ab.square()).sqrt()
        radii = cfg.sigma_extent*ev.sqrt()
        seen = good & (z < cfg.far) & (xy[:, 0]+radii >= 0) & (xy[:, 1]+radii >= 0)
        seen &= (xy[:, 0]-radii <= camera.width) & (xy[:, 1]-radii <= camera.height)
        radii = torch.where(seen, radii, 0.)
        bounds = torch.cat((xy, radii[:, None], z[:, None]), 1)
    length = torch.linalg.vector_norm(center, dim=1, keepdim=True)
    rows = torch.cat((xy, conic, opacity[:, None], length, gain, normal, rgb,
                      torch.zeros_like(length)), 1)
    return rows, xy, bounds


class _Image(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, pixels, offsets, ids, absolute, settings):
        image, tape = extension().forward(rows, pixels, offsets, ids, *settings, False)
        ctx.save_for_backward(rows, pixels, offsets, ids, tape)
        ctx.absolute = absolute
        ctx.settings = settings
        return image

    @staticmethod
    def backward(ctx, incoming):
        rows, pixels, offsets, ids, tape = ctx.saved_tensors
        dr, absgrad = extension().backward(rows, pixels, offsets, ids, *ctx.settings, tape,
                                           incoming.contiguous())
        ctx.absolute.copy_(absgrad)
        return dr, None, None, None, None, None


def ray_inputs(camera, cfg, bounds):
    w, h = camera.width, camera.height
    offsets, ids = tile_members_cuda(bounds, width=w, height=h, tile_size=8, near=cfg.near, far=cfg.far)
    rays = pixel_rays(camera.K, width=w, height=h)
    uv = (rays @ camera.K.T)[:, :, :2]
    pixels = torch.cat((uv, torch.linalg.vector_norm(rays, dim=-1, keepdim=True).reciprocal()), -1)
    return rays, pixels, offsets.int(), ids.int(), (w, h, cfg.near, cfg.far, cfg.sigma_extent)


def decode(image, xy, radii, background):
    from ....studio.renderers import RenderOutput

    rgb, alpha, numerator, normal, median = image.split((3, 1, 1, 3, 1), dim=-1)
    depth = torch.where(alpha > 1.e-8, numerator/alpha.clamp_min(1.e-8), 0.)
    rgb = rgb + (1-alpha)*image.new_tensor(background)
    zero = torch.zeros_like(alpha)
    return RenderOutput(rgb, alpha, depth, F.normalize(normal, dim=-1), None, zero, median, zero, zero,
                        projected_means=xy, projected_radii=radii, normal_numerator=normal,
                        distortion_profile="none")


class MiloSplat:
    def __init__(self, config, *, mode, **kwargs):
        if mode != "radegs" or config.tile_size != 8 or config.eps2d < 0:
            raise ValueError("MILo splatting needs 8-pixel RaDe-GS tiles with nonnegative eps2d")
        self.config = config

    def render(self, scene, camera, *, selected=None):
        if selected is not None:
            raise ValueError("MILo renders the actual active population")
        rows, xy, bounds = projection(scene, camera, self.config)
        _, pixels, offsets, ids, settings = ray_inputs(camera, self.config, bounds)
        if xy.requires_grad:
            xy.retain_grad()
        xy.absgrad = torch.zeros_like(xy)
        image = _Image.apply(rows, pixels, offsets, ids, xy.absgrad, settings)
        result = decode(image, xy, bounds[:, 2], self.config.background)
        return result.bind_inputs(camera, scene.means)

    @torch.no_grad()
    def contributions(self, model, camera, *, include_depth=False, scene=None):
        from ....studio.milo_population import GaussianContributions
        from ....studio.renderers import GaussianView

        if scene is None:
            scene = GaussianView.from_model(model)
        rows, _, bounds = projection(scene, camera, self.config, color=False)
        rays, pixels, offsets, ids, settings = ray_inputs(camera, self.config, bounds)
        importance, strength, winner = extension().forward(rows, pixels, offsets, ids, *settings, True)
        valid = winner >= 0
        depth = None
        if include_depth:
            idx = winner.clamp_min(0).flatten().long()
            r = camera.world_to_camera[:3, :3]
            local_ray = rays.reshape(-1, 3) @ r
            local_center = scene.means[idx]-camera.origin
            axes = rotation_matrix(scene.quats[idx])/scene.scales[idx, None]
            a = (local_ray[:, :, None]*axes).sum(1)
            b = (local_center[:, :, None]*axes).sum(1)
            z = (a*b).sum(1)/a.square().sum(1)
            depth = torch.where(valid, z.view_as(valid), 0.)[..., None]
        if not bool(torch.isfinite(importance).all() & torch.isfinite(strength).all()):
            raise FloatingPointError("Non-finite MILo weights")
        return GaussianContributions(importance, strength, depth, valid)
