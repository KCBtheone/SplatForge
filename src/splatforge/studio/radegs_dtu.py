"""RaDe-GS DTU training, using the Studio trainer and its checkpoint format."""

from dataclasses import replace
import math

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ..integrations.radegs_filter3d import convolve_fields
from ..providers.torch.gaussian.milo_match import _Range, camera_pairs, paired_losses
from .densification import GaussianDensifier
from .milo_population import ProgressiveDensifier
from .pipeline import GaussianPipeline
from .renderers import GaussianView
from .step import StepResult


class RaDeDensifier(ProgressiveDensifier):
    @torch.no_grad()
    def observe(self, output, model):
        xy = output.projected_means
        if xy.grad is None or getattr(xy, "absgrad", None) is None:
            raise RuntimeError("RaDe-GS DTU requires both signed and absolute pixel gradients")
        GaussianDensifier.observe(self, output, model)
        scale = xy.new_tensor([output.rgb.shape[1] / 2, output.rgb.shape[0] / 2])
        # The third densification channel is the sum of absolute NDC components.
        self.absolute += (xy.absgrad.reshape(-1, 2) * scale).sum(1) * (output.projected_radii > 0)


@torch.no_grad()
def sampling_sigma(points, cameras):
    """Minimum visible camera z on a 15% overscan, in world units per pixel."""
    nearest = points.new_full((len(points),), torch.inf)
    max_fx = torch.stack([c.K[0, 0] for c in cameras]).max()
    for camera in cameras:
        view = camera.world_to_camera
        center = torch.addmm(view[:3, 3], points, view[:3, :3].T)
        z = center[:, 2]
        extent = center.new_tensor((camera.width, camera.height)) * .575
        inside = (center[:, :2].abs() * camera.K.diagonal()[:2] <= z[:, None] * extent).all(1)
        nearest = torch.where(inside & (z > .2), torch.minimum(nearest, z), nearest)
    seen = nearest.isfinite()
    if not seen.any():
        raise ValueError("No visible RaDe-GS training points")
    return torch.where(seen, nearest, nearest[seen].max()) * (math.sqrt(.2) / max_fx)


def dtu_step(context):
    pipeline, optimizer = context.pipeline, context.optimizer
    step = context.iteration + 1
    pipeline.model.train()
    optimizer.zero_grad(set_to_none=True)
    pipeline.update_learning_rates(step, optimizer)
    loss, terms, render = pipeline.training_loss(context.sample(), step)
    loss.backward()
    grads = [p.grad for p in pipeline.parameters() if p.grad is not None]
    if context.check_gradients is not None:
        ok = context.check_gradients() and torch.isfinite(loss)
    else:
        # One device synchronization for all groups, including exposure.
        ok = torch.stack([loss.detach(), *torch._foreach_norm(grads, float("inf"))]).isfinite().all()
    if not ok:
        raise FloatingPointError(f"Nonfinite loss or gradient at RaDe-GS step {step}")
    context.begin_update()
    pipeline.update_population(render, step, optimizer)
    if step < pipeline.config.train.steps:
        optimizer.step()
    return StepResult(loss.detach(), {key: value.detach() for key, value in terms.items()})


class RaDePipeline(GaussianPipeline):
    densifier_type = RaDeDensifier

    def __init__(self, config, method):
        if (config.data.test_every or config.data.init_from_priors
                or not config.model.appearance or not config.model.paper_sh_lr_split
                or config.densify.absolute_gradients or config.densify.gradient_space != "ndc"
                or config.loss.depth_distortion or not config.loss.radegs_normalize_numerator
                or config.loss.patch_radius != 3 or config.render.eps2d or config.render.antialiased):
            raise ValueError("Use the DTU preset for RaDe-GS exposure, projection and supervision")
        if torch.device(config.train.device).type != "cuda":
            raise ValueError("gsplat-radegs-dtu requires CUDA")
        method.training_step = dtu_step
        super().__init__(config, method)
        data = self.data
        if len(data.train_indices) != len(data.frames) or len(data.frames) > config.data.cache_images:
            raise ValueError("RaDe-GS DTU needs cache_images >= the number of training views")
        data.train_indices = sorted(data.train_indices, key=lambda i: data.frames[i].image.name)
        self.cameras = []
        for i in data.train_indices:
            frame = data.frames[i]
            c = frame.camera
            if frame.mask is not None:
                raise ValueError("RaDe-GS DTU uses original RGB, not training masks")
            w, h = round(c.width / config.data.downscale), round(c.height / config.data.downscale)
            with Image.open(frame.image) as image:
                if image.mode != "RGB" or image.size != (c.width, c.height):
                    raise ValueError(f"Expected full-size DTU RGB at {frame.image}")
                rgb = np.array(image.resize((w, h), Image.Resampling.BICUBIC))
            k = c.K.clone()
            k[0, 0] *= w / c.width
            k[1, 1] *= h / c.height
            k[0, 2], k[1, 2] = w / 2, h / 2
            cam = replace(c, K=k, width=w, height=h).to(self.model.device)
            target = torch.from_numpy(rgb).to(self.model.device, torch.float32) / 255.
            data.cache[i] = dict(camera=cam, image=target, index=i, mask=target.new_ones((h, w, 1)))
            self.cameras.append(cam)
        self.pairs = camera_pairs(self.cameras, data.train_indices) if config.loss.multiview else {}
        self.sigma = sampling_sigma(self.model.means, self.cameras)
        self.growths = self.resets = 0

    def make_model(self, points, colors):
        model = super().make_model(points, colors)
        with torch.no_grad():
            model.params["log_scales"].clamp_min_(.5 * math.log(1.e-7))
        # One shared scalar gain and bias per camera on L1 only.
        model.appearance = torch.nn.Parameter(points.new_zeros((len(self.data.frames), 2)))
        return model

    def parameter_groups(self):
        groups = super().parameter_groups()
        for group in groups:
            group["fused"] = True
        return groups

    def _filtered_scene(self):
        model = self.model
        scales, alpha = convolve_fields(model.scales, model.opacities, self.sigma)
        return GaussianView(model.means, F.normalize(model.quats, dim=-1), scales,
                            alpha, model.sh, int(model.active_sh_degree))

    def render(self, camera, *, selected=None):
        return self.renderer.render(self._filtered_scene(), camera, selected=selected,
                                    compute_distortion=False)

    def _ranges(self, scene, camera, uv):
        # Query the same continuous depth planes used in the main image, in
        # the neighbor camera's tile order. The query uses pixel minus center.
        backend = self.renderer
        radius, xy, z, conic, _, t, plane, _ = backend.geometry(scene, camera)
        w, h = camera.width, camera.height
        cols, rows = (w + 7) // 8, (h + 7) // 8
        _, isects, ids = backend.intersections(xy, radius, z, 8, cols, rows, packed=False)
        starts = backend.offsets(isects, 1, cols, rows).reshape(-1)
        offsets = F.pad(starts, (0, 1), value=ids.numel())
        query = torch.cat((xy[0], conic[0], scene.opacities[:, None], t[0, :, None],
                           -plane[0], xy.new_zeros((len(scene.means), 7))), dim=1)
        return _Range.apply(query, uv.contiguous(), offsets, ids, w, h)

    def training_loss(self, sample, step):
        from ..providers.torch.gaussian.bound_ewa import _PhotoSSIM

        cfg = self.config.loss
        camera, target = sample["camera"], sample["image"]
        scene = self._filtered_scene()
        geometric = step >= cfg.geometric_start
        if geometric:
            output = self.renderer.render(scene, camera, compute_distortion=False)
        else:
            output = self.renderer.render_rgb(scene, camera)
        output.bind_inputs(camera, scene.means)
        gain, bias = self.model.appearance[sample["index"]]
        l1 = (output.rgb * gain.exp() + bias - target).abs().mean()
        terms = {"photometric": torch.lerp(l1, _PhotoSSIM.apply(output.rgb, target), cfg.ssim)}
        if geometric:
            normals, _ = self.ops("geometry.depth_normals@1", output.depth[..., 0], camera.K)
            terms["normal_consistency"] = cfg.normal * (1 - (normals * output.normals).sum(-1)).mean()
            if cfg.multiview:
                pairs = paired_losses(self, sample, output,
                                      query=lambda cam, uv: self._ranges(scene, cam, uv))
                for name, value in pairs.items():
                    terms[name] = value * (cfg.multiview / (camera.width * camera.height))
        return sum(terms.values()), terms, output

    @torch.no_grad()
    def update_population(self, output, step, optimizer):
        cfg = self.config.densify
        if not cfg.enabled:
            return
        if step < cfg.stop:
            self.densifier.observe(output, self.model)
            if step > cfg.start and step % cfg.interval == 0:
                self.densifier.grow(self.model, optimizer)
                self.sigma = sampling_sigma(self.model.means, self.cameras)
                self.growths += 1
            if cfg.reset_opacity_every and step % cfg.reset_opacity_every == 0:
                self.densifier.reset_opacity(self.model, optimizer, self.sigma)
                self.resets += 1
        elif step > cfg.stop and step % 100 == 0 and step < self.config.train.steps - 100:
            self.sigma = sampling_sigma(self.model.means, self.cameras)

    def statistics(self):
        return dict(super().statistics(), growths=self.growths, resets=self.resets)

    def state_dict(self):
        return dict(super().state_dict(), filter_sigma=self.sigma,
                    growths=self.growths, resets=self.resets)

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.sigma = state["filter_sigma"].to(self.model.means)
        if self.sigma.shape != (self.model.count,) or not (self.sigma > 0).all():
            raise ValueError("Invalid RaDe-GS filter checkpoint")
        self.growths, self.resets = state["growths"], state["resets"]

    def save_representation(self, output):
        from ..mesh.io import write_gaussians
        path = output / "gaussians.ply"
        write_gaussians(path, self.model, filter_sigma=self.sigma)
        return dict(kind="gaussians", count=self.model.count, path=str(path), filter3d_baked=True)


class RaDeExporter:
    """Integrate unmasked expected z in the author's DTU camera convention."""

    @torch.no_grad()
    def export(self, pipeline, path, config):
        import open3d as o3d

        if not isinstance(pipeline, RaDePipeline):
            raise ValueError("radegs-dtu requires the trained DTU filter")
        if config.mask_background or config.alpha_min != 0.:
            raise ValueError("The RGB DTU mesh uses all finite rendered depths")
        grid = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"), attr_channels=(1, 1, 3),
            attr_dtypes=(o3d.core.float32,) * 3, voxel_size=config.voxel_size,
            block_resolution=16, block_count=50000, device=o3d.core.Device("CPU:0"),
        )
        scene = pipeline._filtered_scene()
        for camera in pipeline.cameras:
            render = pipeline.renderer.render(scene, camera, compute_distortion=False)
            depth = render.depth[..., 0]
            if not depth.isfinite().all():
                raise FloatingPointError("Nonfinite RaDe-GS mesh depth")
            white = (render.rgb + 1 - render.alpha).clamp(0, 1)
            depth_image = o3d.t.geometry.Image(depth.contiguous().cpu().numpy())
            color_image = o3d.t.geometry.Image(white.contiguous().cpu().numpy())
            # Studio uses half-integer pixel centers. Open3D uses integer centers.
            k = camera.K.cpu().double().numpy()
            k[:2, 2] -= .5
            intrinsics = o3d.core.Tensor(k)
            pose = o3d.core.Tensor(camera.world_to_camera.cpu().double().numpy())
            args = (intrinsics, pose, 1., config.depth_max, config.truncation / config.voxel_size)
            blocks = grid.compute_unique_block_coordinates(depth_image, *args)
            grid.integrate(blocks, depth_image, color_image, *args)
        mesh = grid.extract_triangle_mesh().to_legacy()
        if not len(mesh.triangles):
            raise ValueError("RaDe-GS TSDF extraction produced no triangles")
        labels, sizes, _ = mesh.cluster_connected_triangles()
        sizes = np.asarray(sizes)
        mesh.remove_triangles_by_mask(sizes[np.asarray(labels)] < max(int(sizes.max()), 50))
        mesh.remove_unreferenced_vertices()
        mesh.remove_degenerate_triangles()
        if not len(mesh.triangles) or not np.isfinite(np.asarray(mesh.vertices)).all():
            raise ValueError("RaDe-GS mesh is empty or nonfinite")
        mesh.compute_vertex_normals()
        if not o3d.io.write_triangle_mesh(str(path), mesh):
            raise OSError(f"Failed to write {path}")
        return dict(exporter="radegs-dtu", path=str(path), views=len(pipeline.cameras),
                    vertices=len(mesh.vertices), faces=len(mesh.triangles), voxel=config.voxel_size,
                    truncation=config.truncation, depth_max=config.depth_max)
