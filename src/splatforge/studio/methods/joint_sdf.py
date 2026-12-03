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
from .gsdf_field import ProgressiveGrid, normal_variation, smoothing_weight, sphere_network
from .scaffold_growth import ScaffoldGrowth


def _depth_loss(prediction, target, radius, cutoff):
    residual = (prediction - target.detach()).abs() / radius
    selected = (residual > 0) & (residual <= cutoff)
    return torch.where(selected, residual, 0.0).sum() / selected.sum().clamp_min(1)


class JointScene(GaussianScene):
    def __init__(self, points, colors, config, n_views, *, legacy=False, fourier=False, native_cuda=False):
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
                config.geometry_profile, config.hash_log2_size, native_cuda=native_cuda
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
        return JointScene(
            points, colors, self.config.model, len(self.data.frames),
            legacy=architecture == "legacy-fourier", fourier=architecture != "scaffold-grid",
            native_cuda=self.config.render.native_cuda,
        )

    def load_state_dict(self, state):
        legacy = "anchor_mlp.0.weight" in state["model"]
        fourier = "encoding.tables.0" not in state["model"]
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
        extent = float(self.camera_extent) if cfg.spatial_lr_scale == "camera-radius" else 1.0
        schedules = {"means": (cfg.means_lr * extent, cfg.means_lr_final * extent),
                     "offsets": (0.01 * extent, 0.0001 * extent),
                     "opacity_head": (0.002, 0.00002), "color_head": (0.008, 0.00005)}
        fraction = min(step / 45000, 1)
        for group in optimizer.param_groups:
            if group["name"] in schedules:
                initial, final = schedules[group["name"]]
                group["lr"] = initial ** (1 - fraction) * final ** fraction

    @torch.no_grad()
    def _anchor_visibility(self, camera):
        if not isinstance(self.densifier, ScaffoldGrowth):
            return None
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
        gs_background = background if self.model.fourier else torch.rand_like(background)
        gs_image = output.rgb + (1 - output.alpha) * (gs_background - background)
        objective = photometric_loss if self.model.fourier else paper_photometric_loss
        terms = {
            "gaussian_rgb": objective(gs_image, sample["image"], self.config.loss.ssim),
        }
        if not self.model.legacy:
            terms["gaussian_scale"] = 0.01 * view.scales.prod(dim=-1).sum() / max(1, len(view.scales))
        if step >= self.config.train.gaussian_warmup:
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

    @torch.no_grad()
    def after_backward(self, output):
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
