"""Opt-in scan24 training recipe on the Studio model, renderer and checkpoints."""

from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..providers.torch.gaussian.reference import rotation_matrix
from .densification import GaussianDensifier
from .losses import masked_mean
from .pipeline import GaussianPipeline
from .renderers import RenderOutput, project_geometry
from .step import StepResult
from .vcr_losses import reference_ssim_loss


def _pixel_grid(camera):
    x = torch.arange(camera.width, device=camera.K.device, dtype=camera.K.dtype)
    y = torch.arange(camera.height, device=camera.K.device, dtype=camera.K.dtype)
    return torch.stack(torch.meshgrid(x, y, indexing="xy"), -1)


def _rays(pixels, k):
    return F.pad((pixels - k[:2, 2]) / k.diagonal()[:2], (0, 1), value=1.)


def depth_normals(depth, rays):
    xyz = depth * rays
    dx = xyz[1:-1, 2:] - xyz[1:-1, :-2]
    dy = xyz[2:, 1:-1] - xyz[:-2, 1:-1]
    n = F.normalize(torch.linalg.cross(dy, dx, dim=-1), dim=-1)
    return F.pad(n, (0, 0, 1, 1, 1, 1))


def edge_weights(rgb):
    x = (rgb[1:-1, 2:] - rgb[1:-1, :-2]).abs().mean(-1)
    y = (rgb[2:, 1:-1] - rgb[:-2, 1:-1]).abs().mean(-1)
    strength = torch.maximum(x, y)
    lo, hi = torch.aminmax(strength)
    norm = (strength - lo) / (hi - lo).clamp_min(1e-12)
    return F.pad((1 - norm).square(), (1, 1, 1, 1))


def _sample(field, coords, *, border=False):
    h, w = field.shape
    scale = coords.new_tensor((2 / (w - 1), 2 / (h - 1)))
    grid = (coords * scale - 1).reshape(1, -1, 1, 2)
    values = F.grid_sample(field[None, None], grid, align_corners=True,
                           padding_mode="border" if border else "zeros")
    return values.reshape(coords.shape[:-1])


def _project(xyz, k):
    return xyz[..., :2] / xyz[..., 2:].clamp_min(.001) * k.diagonal()[:2] + k[:2, 2]


def reprojection(pixels, rays, depth, other_depth, transform, k, other_k):
    """Forward project, sample the other surface and return pixel round-trip error."""
    rot, offset = transform[:3, :3], transform[:3, 3]
    in_other = (depth * rays) @ rot.T + offset
    uv = _project(in_other, other_k)
    z = _sample(other_depth[..., 0], uv, border=True)
    back = (_rays(uv, other_k) * z[..., None] - offset) @ rot
    error = torch.linalg.vector_norm(_project(back, k) - pixels, dim=-1)
    h, w = other_depth.shape[:2]
    inside = ((in_other[..., 2] > .1) & (uv[..., 0] > 0) & (uv[..., 0] < w)
              & (uv[..., 1] > 0) & (uv[..., 1] < h))
    return error, inside


def patch_penalty(target, sample):
    a = target - target.mean(-1, keepdim=True)
    b = sample - sample.mean(-1, keepdim=True)
    covariance = (a * b).sum(-1)
    variance = a.square().sum(-1) * b.square().sum(-1)
    return (1. - covariance.square() / (variance + 1e-8)).clamp(0., 2.)


def plane_match(pixels, normals, distances, reference, neighbor, transform, k, other_k, radius):
    # DTU uses NCC scale 0.5, so patches are read from full-resolution grayscale.
    delta = torch.arange(-radius, radius + 1, device=pixels.device, dtype=pixels.dtype)
    stencil = torch.cartesian_prod(delta, delta)
    source = 2 * pixels[:, None, :] + stencil
    direction = _rays(.5 * source, k)
    r, t = transform[:3, :3], transform[:3, 3]
    # Apply the plane-induced projective map without forming one K H K^-1 per patch.
    matrix = r - t[None, :, None] * (normals / distances.clamp_min(1e-6))[:, None, :]
    mapped = torch.bmm(direction, matrix.transpose(1, 2))
    uv = mapped[..., :2] / (mapped[..., 2:] + 1e-10)
    destination = 2 * (uv * other_k.diagonal()[:2] + other_k[:2, 2])
    return patch_penalty(_sample(reference, source), _sample(neighbor, destination))


def _neighbors(data):
    ids = data.train_indices
    cameras = [data.frames[i].camera for i in ids]
    centers = torch.stack([c.origin for c in cameras]).cpu().numpy()
    axes = torch.stack([c.world_to_camera[2, :3] for c in cameras]).cpu().numpy()
    angles = np.arccos(np.clip(axes @ axes.T, -1., 1.))
    separation = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    result = {}
    for row, index in enumerate(ids):
        dist = separation[row]
        angle = angles[row]
        choices = np.flatnonzero((dist > .01) & (dist < 1.5) & (angle < np.pi / 6))
        ranked = np.lexsort((angle[choices], dist[choices]))
        result[index] = [ids[i] for i in choices[ranked[:8]]]
    return result


class AuthorDensifier(GaussianDensifier):
    """Record signed and absolute screen gradients independently for large splats."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._clear_extra()

    def _clear_extra(self):
        self.absolute = torch.zeros_like(self.gradient)
        self.max_radius = torch.zeros_like(self.gradient)

    def state_dict(self):
        return dict(super().state_dict(), absolute=self.absolute, max_radius=self.max_radius)

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.absolute = state["absolute"].to(self.gradient)
        self.max_radius = state["max_radius"].to(self.gradient)
        if self.absolute.shape != self.gradient.shape or self.max_radius.shape != self.gradient.shape:
            raise ValueError("AmbiSuR observation state does not match the model")

    @torch.no_grad()
    def observe(self, output, model):
        super().observe(output, model)
        radius = output.projected_radii
        if output.observed is None or output.projected_means.grad is None:
            raise RuntimeError("AmbiSuR requires observed rows and signed screen derivatives")
        h, w = output.rgb.shape[:2]
        raw = output.projected_means.absgrad
        magnitude = torch.linalg.vector_norm(raw * raw.new_tensor((w / 2, h / 2)), dim=-1)
        self.absolute.add_(torch.where(radius > 0, magnitude, 0))
        torch.maximum(self.max_radius, torch.where(output.observed.bool(), radius, 0),
                      out=self.max_radius)

    @torch.no_grad()
    def prune(self, model, optimizer, keep):
        ids = keep.nonzero(as_tuple=True)[0]
        if len(ids) == 0:
            raise FloatingPointError("The multi-view trim would discard every Gaussian")
        if len(ids) < model.count:
            self._replace(model, optimizer, ids, ids[:0])
            self._clear_extra()

    @torch.no_grad()
    def grow(self, model, optimizer, iteration):
        settings = self.config
        hits = self.observations.clamp_min(1)
        large = model.scales.amax(-1) > self.extent * settings.grow_scale_fraction
        chosen = self.gradient / hits >= settings.gradient_threshold
        small = (chosen & ~large).nonzero(as_tuple=True)[0]
        split = chosen & large
        absolute = self.absolute / hits
        extra = (large & ~chosen & (self.max_radius > 20) & (absolute >= .0008))
        room = settings.max_gaussians - model.count - len(small) - int(split.sum())
        if room < 0:
            raise RuntimeError("DTU growth exceeded the 6M Gaussian budget")
        limit = min(room, 50_000)
        if int(extra.sum()) > limit:
            top = absolute.masked_fill(~extra, -1.).topk(limit).indices
            extra.zero_()
            extra[top] = True
        split |= extra
        parents = split.nonzero(as_tuple=True)[0].repeat(2)
        children = torch.cat((small, parents))
        scales = model.scales[children]
        shift = torch.randn_like(scales) * scales
        centers = model.means[children] + torch.bmm(
            rotation_matrix(model.quats[children]), shift.unsqueeze(-1)
        ).squeeze(-1)
        logs = model.params["log_scales"][children].clone()
        logs[len(small):] -= math.log(1.6)
        # Filter the parents and their newly created children at their respective sizes.
        keep = model.opacities >= settings.prune_opacity
        live = keep & ~split
        survive = keep[children]
        if iteration > settings.reset_opacity_every:
            bound = self.extent * settings.prune_scale_fraction
            live &= model.scales.amax(-1) <= bound
            survive &= logs.amax(-1).exp() <= bound
        self._replace(model, optimizer, live.nonzero(as_tuple=True)[0], children[survive],
                      child_means=centers[survive], child_log_scales=logs[survive])
        self._clear_extra()

    @torch.no_grad()
    def reset_opacity(self, model, optimizer):
        p = model.params["opacity_logits"]
        p.clamp_(max=math.log(.01 / .99))
        for name in ("exp_avg", "exp_avg_sq"):
            optimizer.state[p][name].zero_()
        p.grad = None


class AmbiSuRDTURenderer:
    """Project planar splats once and reuse the tile order for both depth paths."""

    shared_ambiguity = True

    def __init__(self, config, *, mode, trunc_sigma, ops):
        if mode != "ambisur":
            raise ValueError("cuda-ambisur-shared is specific to AmbiSuR DTU")
        self.config, self.ops, self.extent = config, ops, trunc_sigma

    def render(self, scene, camera, *, selected=None, isolated_depth=False):
        from ..providers.torch.gaussian.ambisur_raster import render_planar
        from ..providers.torch.gaussian.tile_binning_cuda import tile_members_cuda

        if isolated_depth and selected is None:
            raise ValueError("The isolated depth adjoint needs a Gaussian selection")
        cfg, near = self.config, .2
        means, _, _, _, centers, _, filtered = project_geometry(
            scene, camera, self.ops, cfg.eps2d, near, ambisur_dtu=True
        )
        # Only the main image contributes to the projected gradient used for growth.
        screen = centers.clone() if isolated_depth else centers
        if screen.requires_grad:
            screen.retain_grad()
            screen.absgrad = torch.zeros_like(screen)
        with torch.no_grad():
            a, b, d = filtered[:, 0, 0], filtered[:, 1, 0], filtered[:, 1, 1]
            span = (.25 * (a - d).square() + b.square()).clamp_min(.1).sqrt()
            radius = (3 * (.5 * (a + d) + span).sqrt()).ceil()
            bounds = torch.cat((screen, radius[:, None], means[:, 2:3]), dim=1)
            offsets, rows = tile_members_cuda(
                bounds, width=camera.width, height=camera.height,
                tile_size=cfg.tile_size, near=near, far=cfg.far,
            )
            touched = torch.zeros_like(radius, dtype=torch.bool)
            touched.index_fill_(0, rows, True)
            radius.masked_fill_(~touched, 0)
        axis = scene.scales.detach().argmin(-1)
        world = rotation_matrix(scene.quats).gather(2, axis[:, None, None].expand(-1, 3, 1))
        normal = world.squeeze(-1) @ camera.world_to_camera[:3, :3].T
        normal = torch.where((normal * means).sum(-1, keepdim=True) > 0, -normal, normal)
        distance = (normal * means).sum(-1)
        conic = torch.linalg.inv(filtered)
        color = self.ops("gaussian.sh_color@1", scene.sh, scene.means - camera.origin,
                         degree=scene.sh_degree)
        rays = self.ops("camera.pixel_rays@1", camera.K, width=camera.width, height=camera.height)
        if selected is None:
            selected = torch.zeros_like(touched)
        extra = None
        if isolated_depth:
            extra = (None, torch.cat((centers, conic.flatten(1), scene.opacities[:, None],
                                      normal, distance[:, None]), dim=1))
        *channels, numerator, offset, observed, auxiliary = render_planar(
            screen, conic, scene.opacities, color, normal, distance, color,
            selected, rays, camera.K, offsets, rows, tile_size=cfg.tile_size, near=near,
            far=cfg.far, extent=self.extent, background=cfg.background, isolated=extra, author=True,
        )
        return RenderOutput(
            *channels, projected_means=screen, projected_radii=radius, distortion_profile="none",
            isolated_depth=auxiliary, normal_numerator=numerator,
            plane_distance=offset, observed=observed,
        )


class AuthorPipeline(GaussianPipeline):
    densifier_type = AuthorDensifier

    def __init__(self, config, method):
        super().__init__(config, method)
        if not config.author_recipe or not getattr(self.renderer, "shared_ambiguity", False):
            raise ValueError("AmbiSuR DTU requires the explicit author recipe and shared rasterizer")
        self.neighbors = _neighbors(self.data)
        self.views = {}
        self._training_cameras = {}
        self._grid = {}
        with torch.no_grad():
            self.model.params["log_scales"].clamp_(min=.5 * math.log(1e-7))

    def training_camera(self, index):
        # Supervision uses the original RGB and depth independently. Only the
        # resized camera from the regular sample is needed on the device.
        if index not in self._training_cameras:
            camera = self.data.sample(index)["camera"]
            self._training_cameras[index] = camera.to(self.model.device)
        return self._training_cameras[index]

    def _coordinates(self, camera):
        key = (camera.width, camera.height, camera.K.device)
        if key not in self._grid:
            self._grid[key] = _pixel_grid(camera)
        return self._grid[key]

    @torch.no_grad()
    def supervision(self, index, camera):
        if index not in self.views:
            frame = self.data.frames[index]
            device = self.model.device
            size = (camera.width, camera.height)
            # Preserve training RGB even where an RGBA file has a transparent
            # background. The original mask still belongs to initialization and TSDF.
            with Image.open(frame.image) as image:
                rgb = image.convert("RGB")
                image_low = np.array(rgb.resize(size), dtype=np.float32)
                image_high = np.array(rgb.resize((2 * size[0], 2 * size[1])), dtype=np.float32)
            target = torch.from_numpy(image_low).to(device) / 255
            gray = torch.from_numpy(image_high).to(device) @ target.new_tensor([.299, .587, .114]) / 255
            with np.load(frame.prior, allow_pickle=False) as record:
                depth = torch.as_tensor(record["depth"], dtype=target.dtype, device=device)
                depth = F.interpolate(depth.reshape(1, 1, *depth.shape[:2]), size=size[::-1],
                                      mode="bilinear", align_corners=True)[0, 0, :, :, None]
            rays = _rays(self._coordinates(camera), camera.K)
            # The DTU confidence quantile is zero, retaining every finite pixel.
            self.views[index] = (target, gray, depth, depth_normals(depth, rays), edge_weights(target))
        return self.views[index]

    def author_render(self, camera, selection=None, auxiliary=False):
        return self._render(self.renderer.render, camera, selected=selection, isolated_depth=auxiliary)

    @torch.no_grad()
    def selection(self):
        cfg = self.config.loss
        energy = self.model.params["sh_rest"].flatten(1).square().sum(1).clamp_min(1e-8)
        low, high = torch.quantile(energy, energy.new_tensor(
            (cfg.ambiguity_lower, 1 - cfg.ambiguity_upper)))
        return (energy < low.clamp_max(.2 ** 2)) | (energy > high)

    def multi_view(self, index, camera, output, gray, iteration):
        candidates = self.neighbors[index]
        if not candidates:
            return {}
        partner = random.choice(candidates)
        other = self.training_camera(partner)
        view = self.author_render(other)
        other_gray = self.supervision(partner, other)[1]
        k = camera.K
        pixels = self._coordinates(camera)
        transform = other.world_to_camera @ camera.camera_to_world
        err, inside = reprojection(pixels, _rays(pixels, k), output.depth, view.depth,
                                   transform, k, other.K)
        cfg = self.config.loss
        valid = inside & (err.detach() < cfg.multiview_pixel_threshold)
        weights = torch.exp(-err.detach()) * valid
        geometry = masked_mean(weights * err, valid)
        terms = {"multiview_geometry": cfg.multiview_geometry * geometry}
        ids = valid.flatten().nonzero(as_tuple=True)[0]
        if not len(ids):
            return terms
        # Every 200th iteration the DTU training loop evaluates the complete
        # patch grid. Invalid reprojections have zero weight in that pass.
        if iteration % 200 == 0:
            ids = torch.arange(valid.numel(), device=k.device)
        elif len(ids) > 102400:
            take = np.random.choice(len(ids), 102400, replace=False)
            ids = ids[torch.as_tensor(take, device=k.device)]
        if self.config.fused_patch_match:
            from ..providers.torch.gaussian.ambisur_patch import fused_plane_match as match
        else:
            match = plane_match
        errors = match(pixels.reshape(-1, 2)[ids], output.normal_numerator.reshape(-1, 3)[ids],
                       output.plane_distance.reshape(-1, 1)[ids], gray, other_gray,
                       transform, k, other.K, cfg.patch_radius)
        photo = masked_mean(weights.flatten()[ids] * errors, errors.detach() < .9)
        terms["multiview_photometric"] = cfg.multiview_photometric * photo
        return terms

    def training_loss(self, sample, step):
        iteration = step + 1
        settings = self.config.loss
        camera, index = sample["camera"], sample["index"]
        rgb, gray, depth, prior_normal, weights = self.supervision(index, camera)
        active = step >= settings.ambiguity_start
        out = self.author_render(camera, self.selection() if active else None, active)
        terms = {"photometric": (1 - settings.ssim) * (out.rgb - rgb).abs().mean()
                 + settings.ssim * reference_ssim_loss(out.rgb, rgb)}
        narrow = self.model.scales.min(-1).values
        terms["min_axis"] = 100. * masked_mean(narrow, out.projected_radii > 0)
        if step >= settings.geometric_start:
            terms["prior_depth"] = settings.prior_depth * (out.depth - depth).abs().mean() / self.camera_extent
        if 5000 < iteration <= settings.ray_color_stop:
            # The author's color adjoint is injected per pixel, once per backward.
            # Include its derivative without adding a fictitious reported loss.
            injection = out.ray_color.sum() * settings.ray_color * (1. if active else .5)
            terms["ray_color"] = injection - injection.detach()
        if active:
            rays = _rays(self._coordinates(camera), camera.K)
            alpha = out.alpha.detach()
            surface = depth_normals(out.depth, rays) * alpha
            local = depth_normals(out.isolated_depth, rays) * alpha
            error = (surface - out.normal_numerator).abs().sum(-1)
            terms["normal_consistency"] = settings.normal * (error * weights).mean()
            residual = 1. - (local * prior_normal).sum(-1)
            terms["ambiguity_normal"] = settings.ambiguity_normal * (
                residual * out.ambiguity_mask[..., 0].detach()).mean()
            terms.update(self.multi_view(index, camera, out, gray, iteration))
        return sum(terms.values()), terms, out

    @torch.no_grad()
    def trim(self, optimizer):
        support = torch.zeros(self.model.count, dtype=torch.int32, device=self.model.device)
        for index in self.data.train_indices:
            camera = self.training_camera(index)
            support.add_(self.author_render(camera).observed)
        self.densifier.prune(self.model, optimizer, support >= 2)


def author_update(context):
    p, opt = context.pipeline, context.optimizer
    step = context.iteration
    current = step + 1
    p.model.train()
    opt.zero_grad(set_to_none=True)
    p.update_learning_rates(current, opt)
    loss, terms, image = p.training_loss(context.sample(), step)
    if not torch.isfinite(loss):
        raise FloatingPointError("AmbiSuR author loss is non-finite")
    loss.backward()
    if context.check_gradients is not None:
        valid = context.check_gradients()
    else:
        valid = torch.stack([torch.isfinite(x.grad).all() for x in p.parameters()
                             if x.grad is not None]).all()
    if not valid:
        raise FloatingPointError("AmbiSuR author gradient is non-finite")
    context.begin_update()
    cfg = p.config.densify
    if cfg.enabled and current < cfg.stop:
        p.after_backward(image)
        if current >= cfg.start and current % cfg.interval == 0:
            p.densifier.grow(p.model, opt, current)
        if current % 1000 == 0:
            p.trim(opt)
        if cfg.reset_opacity_every and current % cfg.reset_opacity_every == 0:
            p.densifier.reset_opacity(p.model, opt)
    # The final image is evaluated at iteration 30000 without another Adam update.
    if current < 30000:
        opt.step()
    return StepResult(loss.detach(), {k: x.detach() for k, x in terms.items()})
