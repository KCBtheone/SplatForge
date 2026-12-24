"""View-conditioned Gaussian anchors and reciprocal NeuS supervision."""

from copy import copy
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ...mesh.io import write_mesh
from ...mesh.tetrahedra import marching_tetrahedra
from ...providers.torch.gaussian.reference import pixel_rays
from ..losses import paper_photometric_loss, photometric_loss
from ..model import GaussianScene
from ..pipeline import GaussianPipeline
from ..densification import GaussianDensifier
from ..renderers import GaussianView, project_geometry
from ._gsdf_runtime import _normal_loss
from .gsdf_field import ProgressiveGrid, normal_variation, smoothing_weight, sphere_network, radiance_network
from .scaffold_growth import ScaffoldGrowth


def _depth_loss(prediction, target, radius, cutoff):
    residual = (prediction - target.detach()).abs() / radius
    selected = (residual > 0) & (residual <= cutoff)
    return torch.where(selected, residual, 0.0).sum() / selected.sum().clamp_min(1)


class JointScene(GaussianScene):
    def __init__(self, points, colors, config, n_views, *, legacy=False, fourier=False, native_cuda=False, dtu=False):
        self.dtu = dtu
        self.legacy = legacy
        self.fourier = fourier or legacy
        if native_cuda and self.fourier:
            raise ValueError("GSDF CUDA grid kernels require the scaffold-grid architecture")
        self.offsets_per_anchor = 4 if legacy else 10
        if not legacy:
            cells, assignment = torch.unique((points / 0.001).round(), dim=0, return_inverse=True)
            # Color is carried in the anchor PLY; the neural color head supplies rendered RGB.
            totals = colors.new_zeros(len(cells), 3).index_add_(0, assignment, colors)
            colors = totals / assignment.bincount()[:, None]
            points = cells * 0.001
        super().__init__(points, colors, config, n_views)
        shape = (len(points), self.offsets_per_anchor, 3)
        if legacy:
            self.params["latent"] = nn.Parameter(points.new_zeros(len(points), 16))
            self.params["offsets"] = nn.Parameter(torch.randn(shape, device=points.device) * 0.15)
            self.anchor_mlp = nn.Sequential(nn.Linear(20, 32), nn.SiLU(), nn.Linear(32, 44)).to(points)
        else:
            self.params["latent"] = nn.Parameter(points.new_zeros(len(points), 32))
            self.params["offsets"] = nn.Parameter(points.new_zeros(shape))
            with torch.no_grad():
                self.params["log_scales"].clamp_min_(np.log(np.sqrt(1e-7)))
            self.params["offset_log_scales"] = nn.Parameter(self.params["log_scales"].detach().clone())
            self.params["quats"].requires_grad_(False)
            self.params["opacity_logits"].requires_grad_(False)

            def head(channels, *activation):
                return nn.Sequential(nn.Linear(35, 32), nn.ReLU(),
                                     nn.Linear(32, channels * self.offsets_per_anchor), *activation).to(points)

            self.opacity_head = head(1, nn.Tanh())
            self.covariance_head = head(7)
            self.color_head = head(3, nn.Sigmoid())
        if self.fourier:
            self.geometry = nn.Sequential(
                nn.Linear(27, 64), nn.Softplus(beta=10), nn.Linear(64, 32),
                nn.Softplus(beta=10), nn.Linear(32, 17),
            ).to(points)
            feature_count = 16
        else:
            self.encoding = ProgressiveGrid(
                config.geometry_profile, config.hash_log2_size, native_cuda=native_cuda, dtu_addressing=dtu
            ).to(points)
            self.geometry = sphere_network(self.encoding.channels).to(points)
            feature_count = 64
        self.appearance_sdf = nn.Sequential(
            nn.Linear(feature_count + 6, 32), nn.SiLU(), nn.Linear(32, 3)
        ).to(points)
        self.log_sharpness = nn.Parameter(points.new_tensor(3.0))
        self.register_buffer("center", (points.amax(0) + points.amin(0)) / 2)
        self.register_buffer(
            "radius", (points.amax(0) - points.amin(0)).norm().clamp_min(1e-4) / 2
        )
        if dtu:
            self.center.zero_()
            self.radius.fill_(.7)
            self.appearance_sdf = radiance_network(64).to(points)
            self.log_sharpness = nn.Parameter(points.new_tensor(.3))
            self.encoding_bg = ProgressiveGrid("dtu", min(19, config.hash_log2_size), native_cuda=native_cuda).to(points)
            self.density_bg = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 8)).to(points)
            self.radiance_bg = radiance_network(8, background=True).to(points)
            self.register_buffer("num_rays", torch.tensor(256, device=points.device))
        self.register_buffer(
            "joint_updates", torch.zeros((), dtype=torch.long, device=points.device)
        )

    def decode(self, camera, visible=None, *, offset_ids=False):
        if not self.legacy:
            ray = F.normalize(self.means - camera.origin, dim=-1)
            features = torch.cat((self.params["latent"], ray), dim=-1)
            opacity = self.opacity_head(features)
            active = opacity > 0
            if visible is not None:
                active = active & visible[:, None]
            anchor, offset = active.nonzero(as_tuple=True)
            shape = (self.count, self.offsets_per_anchor)
            covariance = self.covariance_head(features).reshape(*shape, 7)[anchor, offset]
            color = self.color_head(features).reshape(*shape, 3)[anchor, offset]
            xyz = self.means[anchor] + self.params["offset_log_scales"][anchor].exp() * self.params["offsets"][anchor, offset]
            scale = self.scales[anchor] * covariance[:, :3].sigmoid()
            dc = ((color - 0.5) / 0.28209479177387814)[:, None]
            index = anchor * self.offsets_per_anchor + offset if offset_ids else anchor
            return GaussianView(xyz, F.normalize(covariance[:, 3:], dim=-1), scale,
                                opacity[anchor, offset], dc, 0), index
        ray = self.means - camera.origin
        features = torch.cat(
            (
                self.params["latent"],
                F.normalize(ray, dim=-1),
                (1 + ray.norm(dim=-1, keepdim=True) / self.radius).log(),
            ),
            -1,
        )
        out = self.anchor_mlp(features).reshape(self.count, self.offsets_per_anchor, 11)
        delta, appearance, size, orientation = out.split((1, 3, 3, 4), -1)
        centers = self.means[:, None] + self.scales[:, None] * self.params["offsets"]
        alpha = (delta[..., 0] + self.params["opacity_logits"][:, None]).sigmoid()
        quats = F.normalize(self.quats[:, None] + orientation, dim=-1)
        scales = self.scales[:, None] * (0.2 + size.sigmoid())
        sh = self.sh[:, None].expand(-1, self.offsets_per_anchor, -1, -1)
        sh = torch.cat((sh[:, :, :1] + appearance[:, :, None], sh[:, :, 1:]), 2)
        view = GaussianView(
            centers.flatten(0, 1),
            quats.flatten(0, 1),
            scales.flatten(0, 1),
            alpha.flatten(),
            sh.flatten(0, 1),
            int(self.active_sh_degree),
        )
        indices = torch.arange(len(view.means), device=self.device)
        return view, indices if offset_ids else indices // self.offsets_per_anchor

    def neural_gaussians(self, camera):
        return self.decode(camera)[0]

    def field(self, x):
        p = (x - self.center) / self.radius
        if not self.fourier:
            feature = self.geometry(self.encoding((p + 1) / 2, int(self.joint_updates)))
            return feature[..., 0], feature
        f = p[..., None] * p.new_tensor([1.0, 2.0, 4.0, 8.0]) * torch.pi
        feature = self.geometry(
            torch.cat((p, f.sin().flatten(-2), f.cos().flatten(-2)), -1)
        )
        value = (p.norm(dim=-1) - 0.65 + 0.15 * feature[..., 0]) * self.radius
        return value, feature[..., 1:]

    def sdf_render(self, start, ray, gs_dist, samples):
        # A uniform interval through the bounding sphere plus Gaussian-guided
        # samples on either side of the predicted surface.
        center_t = ((self.center - start) * ray).sum(-1)
        near = (center_t - self.radius * 1.3).clamp_min(0.001)
        far = torch.maximum(center_t + self.radius * 1.3, near + 0.01 * self.radius)
        t = torch.linspace(0, 1, samples, device=ray.device, dtype=ray.dtype)
        coarse = near[:, None].lerp(far[:, None], t)
        distances = coarse
        if gs_dist is not None:
            hint = torch.where(gs_dist > near, gs_dist, (near + far) / 2)
            fine = (hint[:, None] + (t - 0.5) * self.radius * 0.35).clamp(
                min=near[:, None], max=far[:, None]
            )
            distances = torch.cat((coarse, fine), -1).sort(-1).values
        xyz = (start + distances[..., None] * ray[:, None]).requires_grad_(True)
        sdf, features = self.field(xyz)
        grad = torch.autograd.grad(sdf.sum(), xyz, create_graph=True)[0]
        inv_width = self.log_sharpness.exp().clamp(1, 1000) / self.radius
        cdf = (sdf * inv_width).sigmoid()
        alpha = ((cdf[:, :-1] - cdf[:, 1:]) / cdf[:, :-1].clamp_min(1e-7)).clamp(
            0, 0.999
        )
        weights = alpha * F.pad((1 - alpha).cumprod(-1)[:, :-1], (1, 0), value=1.0)
        mass = weights.sum(-1)
        mid = (distances[:, 1:] + distances[:, :-1]) / 2
        g = F.normalize(grad[:, :-1], dim=-1)
        step = int(self.joint_updates)
        smoothing = grad.new_zeros(())
        if not self.fourier and step > 0:
            level = self.encoding.level_count(step)
            epsilon = 2 * self.radius / (32 * self.encoding.growth ** (level - 1))
            smoothing = normal_variation(self.field, xyz[:, :-1], g, epsilon)
        radiance = self.appearance_sdf(
            torch.cat((features[:, :-1], g, ray[:, None].expand_as(g)), -1)
        ).sigmoid()
        return (
            (weights[..., None] * radiance).sum(1),
            (weights * mid).sum(-1) / (mass.clamp_min(1e-7) if self.legacy else 1),
            F.normalize((weights[..., None] * g).sum(1), dim=-1),
            mass,
            (grad.norm(dim=-1) - 1).square().mean(),
            smoothing,
        )

    def parameter_groups(self, config):
        groups = super().parameter_groups(config)
        if self.legacy:
            anchors = (("latent", 0.001), ("offsets", 0.001))
            heads = (("anchor_mlp", 0.001),)
        else:
            anchors = (("latent", config.features_lr), ("offsets", 0.01), ("offset_log_scales", config.scales_lr))
            heads = (("opacity_head", 0.002), ("covariance_head", 0.004), ("color_head", 0.008))
        for name, rate in anchors:
            groups.append({"name": name, "lr": rate, "params": [self.params[name]]})
        for name, rate in heads:
            groups.append({"name": name, "lr": rate, "params": list(getattr(self, name).parameters())})
        if self.dtu:
            for name, modules in (
                ("geometry", [self.encoding, self.geometry]), ("radiance", [self.appearance_sdf]),
                ("background", [self.encoding_bg, self.density_bg, self.radiance_bg]),
            ):
                groups.append(dict(name=name, lr=.01, betas=(.9, .99),
                                   params=[p for module in modules for p in module.parameters()]))
            groups.append(dict(name="variance", lr=.001, betas=(.9, .99), params=[self.log_sharpness]))
            return groups
        if not self.fourier:
            groups.append({"name": "sdf_grid", "lr": 0.01, "betas": (0.9, 0.99),
                           "params": list(self.encoding.parameters())})
        groups.append(
            {
                "name": "neus",
                "lr": 0.001,
                "params": [
                    self.log_sharpness,
                    *self.geometry.parameters(),
                    *self.appearance_sdf.parameters(),
                ],
            }
        )
        return groups


class JointPipeline(GaussianPipeline):
    model_type = JointScene
    densifier_type = ScaffoldGrowth

    def __init__(self, config, method):
        if config.model.architecture != "scaffold-grid":
            self.densifier_type = GaussianDensifier
        super().__init__(config, method)

    def make_model(self, points, colors):
        architecture = self.config.model.architecture
        scene = JointScene(
            points, colors, self.config.model, len(self.data.frames),
            legacy=architecture == "legacy-fourier", fourier=architecture != "scaffold-grid",
            native_cuda=self.config.render.native_cuda, dtu=self.config.data.gsdf_dtu,
        )
        if self.config.train.gsdf_grid == "tinycudann":
            scene.encoding.enable_tcnn()
            scene.encoding_bg.enable_tcnn()
        return scene

    def load_state_dict(self, state):
        legacy = "anchor_mlp.0.weight" in state["model"]
        fourier = "encoding.tables.0" not in state["model"]
        if self.config.train.gsdf_grid == "tinycudann" and (legacy or fourier):
            raise ValueError("tinycudann cannot restore a non-grid checkpoint")
        if self.model.legacy != legacy or self.model.fourier != fourier:
            points = state["model"]["params.means"].to(self.model.device)
            self.model = JointScene(
                points, torch.zeros_like(points), self.config.model, len(self.data.frames),
                legacy=legacy, fourier=fourier, native_cuda=self.config.render.native_cuda,
            )
        self.config.model.architecture = (
            "legacy-fourier" if legacy else "scaffold-fourier" if fourier else "scaffold-grid"
        )
        density_type = ScaffoldGrowth if "offset_visits" in state["densifier"] else GaussianDensifier
        if type(self.densifier) is not density_type:
            self.densifier = density_type(self.config.densify, self.model, extent=self.camera_extent)
        if self.model.dtu:
            saved = state["model"]
            shallow = "radiance_bg.4.weight" not in saved
            if shallow != (len(self.model.radiance_bg) == 4):
                self.model.radiance_bg = radiance_network(
                    8, background=True, legacy_background=shallow,
                ).to(self.model.means)
            sizes = self.model.encoding.restore_layout(saved.get("encoding.lattice_sizes"),
                                                       int(saved["joint_updates"]))
            if self.model.encoding.tcnn is not None and self.model.encoding.resolutions[5] != 129:
                raise ValueError("tinycudann needs the DTU lattice layout")
            state = {**state, "model": {**saved, "encoding.lattice_sizes": sizes}}
        if self.model.dtu and "occupancy.occs" in state["model"]:
            from .gsdf_field import background_grid
            self.model.occupancy = background_grid(self.model.device)
        super().load_state_dict(state)
        if not legacy:
            self.model.params["quats"].requires_grad_(False)
            self.model.params["opacity_logits"].requires_grad_(False)

    def update_learning_rates(self, step, optimizer):
        # Scaffold pretraining uses iterations 0 through 15000 inclusive.
        self._growth_step = step
        self._growth_optimizer = optimizer
        if self.model.legacy:
            return super().update_learning_rates(step, optimizer)
        cfg = self.config.train
        if step == 0 and self.model.dtu and cfg.scaffold_sampling == "author":
            self._start_scaffold()
        extent = float(self.camera_extent) if cfg.spatial_lr_scale == "camera-radius" else 1.0
        schedules = {"means": (cfg.means_lr * extent, cfg.means_lr_final * extent),
                     "offsets": (0.01 * extent, 0.0001 * extent),
                     "opacity_head": (0.002, 0.00002), "color_head": (0.008, 0.00005)}
        epoch = step - cfg.gaussian_warmup
        if self.model.dtu and epoch == 0:
            from .gsdf_field import initialize_dtu_networks

            # A scaffold-only checkpoint can still have the old, unused color
            # head. Preserve its layout for Adam restore, then upgrade it once.
            if int(self.model.joint_updates):
                raise ValueError("cannot initialize a trained DTU field")
            if len(self.model.radiance_bg) == 4:
                old = list(self.model.radiance_bg.parameters())
                group = next(g for g in optimizer.param_groups if g["name"] == "background")
                params = group["params"]
                if (any(p in optimizer.state for p in old)
                        or list(map(id, params[-len(old):])) != list(map(id, old))):
                    raise ValueError("unexpected optimizer state for the unused DTU color network")
                with torch.random.fork_rng(devices=[]):
                    self.model.radiance_bg = radiance_network(8, background=True).to(self.model.means)
                params[-len(old):] = list(self.model.radiance_bg.parameters())
            initialize_dtu_networks(self.model, cfg.seed)
            self.model.num_rays.fill_(cfg.sdf_rays)
        fraction = min(step / 45000, 1)
        for group in optimizer.param_groups:
            if group["name"] in schedules:
                initial, final = schedules[group["name"]]
                group["lr"] = initial ** (1 - fraction) * final ** fraction
            if self.model.dtu and group["name"] in ("geometry", "radiance", "background", "variance"):
                level = sum(epoch >= edge for edge in (2000, 20000, 25000))
                group["lr"] = (1.e-3 if group["name"] == "variance" else 1.e-2) * .1**level

    @torch.no_grad()
    def _start_scaffold(self):
        """The DTU scaffold starts a separate sampling stream after SDF setup."""
        import random

        # The reference resets its scaffold stream to zero. The neural
        # field is initialized independently from train.seed at the boundary.
        random.seed(0)
        torch.manual_seed(0)
        model = self.model
        for head in (model.opacity_head, model.covariance_head, model.color_head):
            if head is model.covariance_head:
                # A dormant 32 -> 32 -> 3 head consumes these CPU draws
                # between opacity and covariance. It has no learned state here.
                torch.rand((32 + 3) * (32 + 1), device="cpu")
            for layer in head:
                if isinstance(layer, nn.Linear):
                    init = nn.Linear(layer.in_features, layer.out_features, device="cpu")
                    layer.load_state_dict(init.state_dict())

    @torch.no_grad()
    def _anchor_visibility(self, camera):
        if not isinstance(self.densifier, ScaffoldGrowth):
            return None
        if self.config.render.backend == "bound-ewa":
            from ...providers.torch.gaussian.bound_ewa import _footprint
            rot = camera.world_to_camera[:3, :3]
            xyz = self.model.means @ rot.T + camera.world_to_camera[:3, 3]
            frame = rot * self.model.params["offset_log_scales"].exp()[:, None]
            cfg = self.config.render
            return _footprint(xyz, frame, camera.K, camera.width, camera.height, cfg.eps2d,
                              cfg.near, scaffold=True)[-1]
        view = GaussianView.from_model(self.model)
        view.scales = self.model.params["offset_log_scales"].exp()
        cfg = self.config.render
        means, _, _, _, xy, _, cov = project_geometry(view, camera, self.ops, cfg.eps2d, cfg.near)
        r = 3 * torch.linalg.eigvalsh(cov)[:, -1].sqrt()
        x, y = xy.unbind(-1)
        return ((means[:, 2] > cfg.near) & (means[:, 2] < cfg.far) &
                (x + r >= 0) & (y + r >= 0) & (x - r < camera.width) & (y - r < camera.height))

    def _render(self, renderer, camera, **kwargs):
        view, _ = self.model.decode(camera, self._anchor_visibility(camera))
        return renderer(view, camera, **kwargs).bind_inputs(camera, view.means)

    def training_loss(self, sample, step):
        camera = sample["camera"]
        visible = self._anchor_visibility(camera)
        view, offsets = self.model.decode(camera, visible, offset_ids=True)
        output = self.renderer.render(view, camera).bind_inputs(camera, view.means)
        output.offset_rows = offsets
        output.anchor_rows = offsets // self.model.offsets_per_anchor
        output.offset_opacity = view.opacities
        output.anchor_visible = visible
        background = output.rgb.new_tensor(self.config.render.background)
        if self.config.train.scaffold_sampling == "author":
            # Background draws use the CPU stream. Reserve the CUDA stream
            # for anchor growth and neural field sampling.
            gs_background = torch.rand(3, device="cpu").to(background)
        else:
            gs_background = background if self.model.fourier else torch.rand_like(background)
        gs_image = output.rgb + (1 - output.alpha) * (gs_background - background)
        objective = photometric_loss if self.model.fourier else paper_photometric_loss
        if self.config.render.backend == "bound-ewa":
            from ...providers.torch.gaussian.bound_ewa import scaffold_photometric
            objective = scaffold_photometric
        terms = {
            "gaussian_rgb": objective(gs_image, sample["image"], self.config.loss.ssim),
        }
        if not self.model.legacy:
            terms["gaussian_scale"] = 0.01 * view.scales.prod(dim=-1).sum() / max(1, len(view.scales))
        if self.model.dtu and step >= self.config.train.gaussian_warmup:
            terms.update(self._dtu_loss(sample, step, output, gs_background))
        elif step >= self.config.train.gaussian_warmup:
            ids = sample["mask"][..., 0].flatten().nonzero().flatten()
            if not len(ids):
                raise ValueError("No foreground rays for joint optimization")
            ids = ids[
                torch.randperm(len(ids), device=ids.device)[
                    : self.config.train.sdf_rays
                ]
            ]
            dirs = pixel_rays(
                camera.K, width=camera.width, height=camera.height
            ).reshape(-1, 3)[ids]
            lengths = dirs.norm(dim=-1)
            rays = F.normalize(dirs @ camera.world_to_camera[:3, :3], dim=-1)
            # Scaffold-GS blends radial distances as colors. Studio depth is
            # alpha-normalized camera z, so restore the composited ray distance.
            alpha = output.alpha.reshape(-1)[ids]
            background_depth = gs_background.mean()
            depth = (
                output.depth.reshape(-1)[ids] * lengths * alpha
                + (1 - alpha) * background_depth
            )
            rotation = camera.world_to_camera[:3, :3]
            if self.model.fourier:
                gs_n = output.normals.reshape(-1, 3)[ids] @ rotation
            else:
                numerator = output.normal_numerator.reshape(-1, 3)[ids] @ rotation
                gs_n = F.normalize(numerator + (1 - alpha[:, None]) * gs_background, dim=-1)
            joint_step = step - self.config.train.gaussian_warmup + 1
            start = self.config.loss.geometric_start
            guided = self.model.legacy or joint_step > start
            rgb, distance, normal, mass, eikonal, smoothing = self.model.sdf_render(
                camera.origin, rays, depth.detach() if guided else None, self.config.train.sdf_samples
            )
            sdf_background = background if self.model.fourier else torch.rand_like(background)
            rgb = rgb + (1 - mass[:, None]) * sdf_background
            terms["sdf_rgb"] = (rgb - sample["image"].reshape(-1, 3)[ids]).abs().mean()
            terms["eikonal"] = 0.1 * eikonal
            if not self.model.fourier:
                terms["smoothing"] = smoothing * smoothing_weight(
                    int(self.model.joint_updates), self.config.model.geometry_profile)
            if self.model.legacy:
                shared = (alpha > 0.05) & (mass > 0.05)
                if shared.any():
                    a = depth[shared] / self.model.radius
                    b = distance[shared] / self.model.radius
                    terms["gaussian_from_sdf"] = 0.1 * (
                        (a - b.detach()).abs().mean() + _normal_loss(gs_n[shared], normal[shared].detach())
                    )
                    terms["sdf_from_gaussian"] = 0.1 * (
                        (a.detach() - b).abs().mean() + _normal_loss(gs_n[shared].detach(), normal[shared])
                    )
                return sum(terms.values()), terms, output
            keep = mass > 0
            if keep.any():
                a, b = depth[keep], distance[keep]
                cfg = self.config.loss
                gs_loss = cfg.prior_depth * _depth_loss(a, b, self.model.radius, 0.1)
                sdf_loss = cfg.prior_depth * _depth_loss(b, a, self.model.radius, 0.1 if guided else 0.5)
                if joint_step >= start:
                    gs_loss = gs_loss + cfg.normal * _normal_loss(gs_n[keep], normal[keep].detach())
                if guided:
                    sdf_loss = sdf_loss + cfg.normal * _normal_loss(gs_n[keep].detach(), normal[keep])
                terms["gaussian_from_sdf"] = gs_loss
                terms["sdf_from_gaussian"] = sdf_loss
        return sum(terms.values()), terms, output

    def _dtu_loss(self, sample, step, output, background):
        from .gsdf_field import dtu_render

        cfg = self.config
        camera, model = sample["camera"], self.model
        # Stage two samples one view, with replacement, including pixels
        # outside the alpha mask. The authors do not apply a training mask.
        iteration = step - cfg.train.gaussian_warmup
        count = int(model.num_rays)
        pixel = torch.randint(camera.width*camera.height, (count,), device=model.device)
        x = pixel % camera.width
        y = pixel // camera.width
        xy = (torch.stack((x, y), -1)+.5-camera.K[:2, 2])/camera.K.diagonal()[:2]
        rot = camera.world_to_camera[:3, :3]
        rays = F.normalize(F.pad(xy, (0, 1), value=1.) @ rot, dim=-1)
        uncovered = 1-output.alpha[y, x]
        distance = output.radial_numerator[y, x, 0] + uncovered[:, 0]*background.mean()
        normal = F.normalize(output.normal_numerator[y, x] @ rot + uncovered*background, dim=-1)
        guided = iteration+1 > cfg.loss.geometric_start
        result = dtu_render(model, camera.origin, rays, distance.detach() if guided else None,
                            cfg.train.sdf_samples, iteration)
        rgb, valid, ids, depth, orientation, mass, regularizer, smooth, work = result
        terms = dict(sdf_rgb=F.l1_loss(rgb[valid], sample["image"][y, x][valid]),
                     eikonal=.1*regularizer, smoothing=smoothing_weight(iteration, "dtu")*smooth)
        # Separate both directions of supervision. After the joint midpoint
        # the DTU training loop divides both coefficients by ten *each update*.
        attenuation = 10. ** -max(iteration+1-15000, 0)
        active = mass > 0
        aligned = ids[active]
        a, b = distance[aligned], depth[active]
        loss = cfg.loss
        gs = loss.prior_depth * _depth_loss(a, b, model.radius, .1)
        sdf = loss.prior_depth * _depth_loss(b, a, model.radius, .1 if guided else .5)
        if iteration+1 >= loss.geometric_start:
            gs = gs + loss.normal * _normal_loss(normal[aligned], orientation[active].detach())
        if guided:
            sdf = sdf + loss.normal * _normal_loss(orientation[active], normal[aligned].detach())
        terms.update(gaussian_from_sdf=gs*attenuation, sdf_from_gaussian=sdf*attenuation)
        budget = cfg.train.sdf_rays * (cfg.train.sdf_samples+256)
        self._rays_next = max(1, min(8192, int(.9*count + .1*int(count*budget/work))))
        return terms

    def statistics(self):
        row = super().statistics()
        if self.model.dtu:
            row.update(rays=int(self.model.num_rays), sharpness=float((self.model.log_sharpness.detach()*10).exp()),
                       joint_updates=int(self.model.joint_updates))
        return row

    @torch.no_grad()
    def after_backward(self, output):
        if self.model.dtu and self._growth_step >= self.config.train.gaussian_warmup:
            # The DTU encoder masks the output of a packed table. Its hidden
            # levels still get zero gradients, Adam steps and weight decay.
            grid = self.model.encoding
            if grid.tables[0].grad is not None:
                step = self._growth_step - self.config.train.gaussian_warmup
                for i in range(grid.level_count(step), grid.levels):
                    table = grid.tables[i]
                    if table.grad is None:
                        table.grad = torch.zeros_like(table)
            # Only the neural branches use decoupled weight decay. Keep the
            # Gaussian Adam state and the shared Studio checkpoint layout.
            for group in self._growth_optimizer.param_groups:
                if group["name"] in ("geometry", "radiance", "background", "variance"):
                    active = [p for p in group["params"] if p.grad is not None]
                    if active:
                        torch._foreach_mul_(active, 1. - .01*group["lr"])
                elif self._growth_step >= 45000:
                    for p in group["params"]:
                        p.grad = None
        if isinstance(self.densifier, ScaffoldGrowth):
            cfg = self.config.densify
            step = self._growth_step
            if cfg.enabled and cfg.stat_start < step < cfg.stop:
                self.densifier.observe_offsets(output)
                if step > cfg.start and step % cfg.interval == 0:
                    guided = step - self.config.train.gaussian_warmup + 1 > self.config.loss.geometric_start
                    self.densifier.adjust(self.model, self._growth_optimizer, guided=guided)
            return
        pixels = output.projected_means
        if pixels is None or pixels.grad is None:
            return
        n = self.model.count
        rows = output.anchor_rows
        proxy = copy(output)
        proxy.projected_means = pixels.new_zeros(n, 2)
        proxy.projected_means.grad = torch.zeros_like(proxy.projected_means).index_add_(0, rows, pixels.grad)
        if self.config.densify.absolute_gradients:
            proxy.projected_means.absgrad = torch.zeros_like(proxy.projected_means).index_add_(0, rows, pixels.absgrad)
        proxy.projected_radii = pixels.new_zeros(n).scatter_reduce_(0, rows, output.projected_radii, reduce="amax")
        proxy.gaussian_rows = self.model.means
        self.densifier.observe(proxy, self.model)

    @torch.no_grad()
    def after_step(self, step, optimizer):
        if step > self.config.train.gaussian_warmup:
            self.model.joint_updates.add_(1)
            if self.model.dtu:
                self.model.num_rays.fill_(self._rays_next)
        if isinstance(self.densifier, ScaffoldGrowth):
            return
        if step > self.config.train.gaussian_warmup:
            cfg = self.config.densify
            if (
                (self.model.legacy or step - self.config.train.gaussian_warmup > self.config.loss.geometric_start)
                and cfg.enabled
                and cfg.start <= step < cfg.stop
                and step % cfg.interval == 0
            ):
                sdf = self.model.field(self.model.means)[0]
                band = self.model.scales.amax(-1).clamp_min(1e-6)
                self.densifier.gradient.mul_((-(sdf / (3 * band)).square()).exp())
        super().after_step(step, optimizer)

    def save_representation(self, output):
        report = super().save_representation(output)
        # Anchor PLY contains the base attributes. Offset decoders and the SDF
        # are also required to render a new view.
        from ..artifacts import save_checkpoint

        weights = Path(output) / "joint_fields.pt"
        save_checkpoint(weights, self.model.state_dict())
        return {
            **report,
            "kind": "gaussian-anchors",
            "weights": str(weights),
            "joint_updates": int(self.model.joint_updates),
        }


class SDFMesh:
    @staticmethod
    def _dtu(model, path, config, field):
        import mcubes

        n = config.mesh_resolution
        radius = float(model.radius)
        bounds = np.full(3, radius)

        def extract(lo, hi):
            axes = [np.linspace(a, b, n, dtype=np.float32) for a, b in zip(lo, hi)]
            slab = np.empty((n, n, 3), dtype=np.float32)
            slab[..., 1] = axes[1][:, None]
            slab[..., 2] = axes[2][None]
            values = np.empty((n, n, n), dtype=np.float32)
            for i, x in enumerate(axes[0]):
                slab[..., 0] = x
                values[i] = -field(slab.reshape(-1, 3)).reshape(n, n)
                if not np.isfinite(values[i]).all():
                    raise ValueError("Nonfinite SDF grid during DTU mesh extraction")
            vertices, faces = mcubes.marching_cubes(values, 0.)
            if not len(faces):
                raise ValueError("No DTU zero crossing inside the learned field")
            return lo + vertices.astype(np.float32)*((hi-lo)/(n-1)), faces

        points, faces = extract(-bounds, bounds)
        lo, hi = points.min(0), points.max(0)
        margin = .1*(hi-lo)
        lower = np.maximum(-bounds, lo-margin)
        upper = np.minimum(bounds, hi+margin)
        if (lower > -bounds).any() or (upper < bounds).any():
            points, faces = extract(lower, upper)
        write_mesh(path, points, faces)
        return dict(exporter="gsdf", path=str(path), vertices=len(points), faces=len(faces),
                    joint_updates=int(model.joint_updates), algorithm="marching-cubes",
                    resolution=n, bounds=[lower.tolist(), upper.tolist()])

    @torch.no_grad()
    def export(self, pipeline, path, config):
        model = pipeline.model
        if not int(model.joint_updates):
            raise ValueError("The SDF has not received a joint optimizer update")
        n = config.mesh_resolution
        axis = np.linspace(-1.15, 1.15, n)
        radius = float(model.radius)
        center = model.center.cpu().numpy()

        def field(xyz):
            result = []
            for start in range(0, len(xyz), config.query_chunk):
                points = torch.as_tensor(
                    xyz[start : start + config.query_chunk],
                    dtype=model.means.dtype,
                    device=model.device,
                )
                result.append(model.field(points)[0].cpu().numpy())
            return np.concatenate(result)

        if getattr(model, "dtu", False):
            return self._dtu(model, path, config, field)

        # Allocate scalar samples on the host. Coordinates and device tensors
        # need only a slab and a query chunk, even for a fine extraction grid.
        lattice = np.empty((n, n, n), dtype=np.float32)
        slab = np.empty((n, n, 3), dtype=np.float64)
        slab[:, :, 1] = axis[:, None] * radius + center[1]
        slab[:, :, 2] = axis[None, :] * radius + center[2]
        for i, u in enumerate(axis):
            slab[:, :, 0] = u * radius + center[0]
            lattice[i] = field(slab.reshape(-1, 3)).reshape(n, n)
        if not np.isfinite(lattice).all():
            raise ValueError("Nonfinite SDF grid during mesh extraction")
        corners = list(product((0, 1), repeat=3))
        inside = [
            lattice[x : x + n - 1, y : y + n - 1, z : z + n - 1] <= 0
            for x, y, z in corners
        ]
        active = np.argwhere(
            np.logical_or.reduce(inside) & ~np.logical_and.reduce(inside)
        )
        if not len(active):
            raise ValueError(
                "Learned SDF has no zero crossing within the extraction bound"
            )
        corners = np.asarray(corners)
        flat_ids = (active[:, None] + corners) @ np.array([n * n, n, 1])
        unique, inverse = np.unique(flat_ids.ravel(), return_inverse=True)
        ids = inverse.reshape(flat_ids.shape)
        ijk = np.column_stack(np.unravel_index(unique, lattice.shape))
        grid = axis[ijk] * radius + center
        values = lattice.ravel()[unique]
        cells = ids[
            :,
            [
                [0, 1, 3, 7],
                [0, 3, 2, 7],
                [0, 2, 6, 7],
                [0, 6, 4, 7],
                [0, 4, 5, 7],
                [0, 5, 1, 7],
            ],
        ].reshape(-1, 4)
        v, f = marching_tetrahedra(
            grid,
            cells,
            values,
            field,
            level=0.0,
            binary_steps=config.binary_steps,
            inside_greater=False,
        )
        if not len(f):
            raise ValueError("Empty SDF mesh")
        write_mesh(path, v, f)
        return {
            "exporter": "gsdf",
            "path": str(path),
            "vertices": len(v),
            "faces": len(f),
            "joint_updates": int(model.joint_updates),
        }
