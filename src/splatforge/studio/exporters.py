"""Independent TSDF and GOF exporters, with explicit protocol metadata."""

from __future__ import annotations

from itertools import product
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from ..mesh.io import write_mesh
from ..mesh.tetrahedra import marching_tetrahedra, triangulate
from ..providers.torch.gaussian.reference import rotation_matrix
from .ambisur_export import AmbiSuRDTUExporter
from .artifacts import StorageManifest, atomic_json, timestamp
from .multiview import sample_image
from .plugins import ComponentRegistry
from .resources import wait_for_capacity


def gaussian_grid(model, config):
    opacity = model.opacities.detach().cpu().numpy()
    chosen = np.flatnonzero(opacity >= config.seed_opacity_min)
    if not len(chosen):
        raise ValueError("no Gaussian passes the mesh seed opacity threshold")
    if config.max_gaussians is not None and len(chosen) > config.max_gaussians:
        # Reduction is an explicit exporter setting, never an unrecorded OOM fallback.
        chosen = chosen[np.argsort(opacity[chosen])[-config.max_gaussians :]]
    indices = torch.as_tensor(chosen, device=model.means.device)
    means = model.means[indices].detach().cpu().numpy()
    scales = model.scales[indices].detach().cpu().numpy()
    rotation = rotation_matrix(model.quats[indices]).detach().cpu().numpy()
    signs = np.asarray([(0.0, 0.0, 0.0), *list(product((-1.0, 1.0), repeat=3))])
    local = signs[None] * scales[:, None] * config.tetra_extent
    points = means[:, None] + np.einsum("nij,nkj->nki", rotation, local)
    flat = points.reshape(-1, 3)
    unique, inverse = np.unique(flat, axis=0, return_inverse=True)
    radii = np.zeros(len(unique))
    np.maximum.at(radii, inverse, np.repeat(scales.max(-1) * config.tetra_extent, 9))
    return unique, triangulate(unique, radii), len(chosen)


class GOFExporter:
    @torch.no_grad()
    def export(self, pipeline, path, config):
        if getattr(getattr(pipeline, "config", None), "author_recipe", False):
            from ..providers.torch.gaussian.gof_field import export

            if (getattr(config, "filter_mesh", False) or getattr(config, "frustum_near", .02) != .02
                    or getattr(config, "frustum_far", 1e6) != 1e6):
                raise ValueError("CUDA GOF DTU uses the original unfiltered tetrahedra and camera frustum")
            return export(pipeline, path, config)
        if getattr(getattr(getattr(pipeline, "config", None), "render", None), "backend", None) == "gof-rays":
            from .methods.gof_mesh import export_mesh

            return export_mesh(pipeline, path, config)
        points, cells, seeds = gaussian_grid(pipeline.model, config)
        inverse = torch.linalg.inv(
            pipeline.ops(
                "gaussian.covariance@1", pipeline.model.quats, pipeline.model.scales
            )
        )
        origins = torch.stack(
            [
                pipeline.data.frames[i].camera.origin.to(pipeline.model.device)
                for i in pipeline.data.train_indices
            ]
        )

        def field(coordinates):
            rows = []
            for start in range(0, len(coordinates), config.query_chunk):
                sample = torch.as_tensor(
                    coordinates[start : start + config.query_chunk],
                    device=pipeline.model.device,
                    dtype=pipeline.model.means.dtype,
                )
                values = pipeline.ops(
                    "gaussian.opacity_field@1",
                    sample,
                    pipeline.model.means,
                    inverse,
                    pipeline.model.opacities,
                    origins,
                    gaussian_chunk=config.gaussian_chunk,
                )
                rows.append(values.cpu().numpy())
            return np.concatenate(rows) if rows else np.empty(0)

        values = field(points)
        vertices, faces = marching_tetrahedra(
            points,
            cells,
            values,
            field,
            level=config.level,
            binary_steps=config.binary_steps,
            inside_greater=True,
        )
        if not len(faces):
            raise ValueError("GOF level set is empty; training output is preserved")
        write_mesh(path, vertices, faces)
        return {
            "exporter": "gof",
            "vertices": len(vertices),
            "faces": len(faces),
            "grid_vertices": len(points),
            "tetrahedra": len(cells),
            "seed_gaussians": seeds,
            "level": config.level,
            "binary_steps": config.binary_steps,
            "training_views": len(origins),
            "path": str(path),
        }


def surface_tsdf_settings(cameras, config):
    """Resolve the automatic bounded 2DGS grid using the training-camera focus."""
    depth = config.depth_max
    if depth == -1:
        poses = torch.stack([camera.camera_to_world[:3, :] for camera in cameras]).double()
        origins, axes = poses[:, :, 3], poses[:, :, 2]
        # Solve for the point with minimum summed squared distance to the
        # optical axes. Use the camera centroid for unconstrained directions.
        centroid = origins.mean(0)
        planes = torch.eye(3, device=poses.device, dtype=poses.dtype) - axes[..., None] * axes[:, None, :]
        offset = torch.linalg.lstsq(planes.reshape(-1, 3).cpu(),
                                   (planes @ (origins - centroid)[..., None]).reshape(-1, 1).cpu()).solution
        focus = centroid + offset[:, 0].to(centroid)
        depth = 2 * (origins - focus).norm(dim=1).min().item()
    if depth <= 0:
        raise ValueError("automatic TSDF bounds need separated views; set export.depth_max for this camera rig")
    voxel = depth / 1024 if config.voxel_size == -1 else config.voxel_size
    truncation = voxel * 5 if config.truncation == -1 else config.truncation
    return replace(config, depth_max=depth, voxel_size=voxel, truncation=truncation)


class TSDFExporter:
    def intrinsics(self, camera):
        return camera.K

    @torch.no_grad()
    def export(self, pipeline, path, config):
        if config.tsdf_backend in ("open3d-surface", "open3d-surface-vbg"):
            if config.tsdf_backend == "open3d-surface-vbg" and pipeline.method.name not in ("qgs", "sof", "gggs"):
                raise ValueError("open3d-surface-vbg requires QGS, SOF or GGGS depth and camera conventions")
            cameras = [pipeline.data.frames[i].camera for i in pipeline.data.train_indices]
            config = surface_tsdf_settings(cameras, config)
            return self._open3d(pipeline, path, config)
        if config.tsdf_backend == "open3d":
            return self._open3d(pipeline, path, config)
        if config.tsdf_backend != "adaptive":
            raise ValueError("TSDF backend must be adaptive or open3d")
        points, cells, seeds = gaussian_grid(pipeline.model, config)
        views = []
        for index in pipeline.data.train_indices:
            sample = pipeline.data.sample(index, pipeline.model.device)
            render = pipeline.render(sample["camera"])
            views.append(
                (sample["camera"], self.intrinsics(sample["camera"]),
                 render.depth.detach(), render.alpha.detach())
            )

        def field(coordinates):
            rows = []
            for start in range(0, len(coordinates), config.query_chunk):
                world = torch.as_tensor(
                    coordinates[start : start + config.query_chunk],
                    device=pipeline.model.device,
                    dtype=pipeline.model.means.dtype,
                )
                accumulator = torch.zeros(len(world), device=world.device)
                weight = torch.zeros_like(accumulator)
                for camera, intrinsics, depth, alpha in views:
                    local = (
                        world @ camera.world_to_camera[:3, :3].T
                        + camera.world_to_camera[:3, 3]
                    )
                    projected = local @ intrinsics.T
                    pixels = projected[:, :2] / projected[:, 2:3].clamp_min(1e-8)
                    observed = sample_image(depth, pixels).squeeze(-1)
                    confidence = sample_image(alpha, pixels).squeeze(-1)
                    delta = observed - local[:, 2]
                    valid = (
                        (local[:, 2] > 0)
                        & (local[:, 2] < config.depth_max)
                        & (observed > 0)
                        & (pixels[:, 0] >= 0.5)
                        & (pixels[:, 0] < camera.width - 0.5)
                        & (pixels[:, 1] >= 0.5)
                        & (pixels[:, 1] < camera.height - 0.5)
                        & (delta >= -config.truncation)
                        & (confidence >= config.alpha_min)
                    )
                    w = valid.to(confidence.dtype) * confidence
                    accumulator += (delta / config.truncation).clamp(-1, 1) * w
                    weight += w
                result = torch.where(
                    weight > 0,
                    accumulator / weight.clamp_min(1e-8),
                    torch.ones_like(weight),
                )
                rows.append(result.cpu().numpy())
            return np.concatenate(rows) if rows else np.empty(0)

        values = field(points)
        vertices, faces = marching_tetrahedra(
            points,
            cells,
            values,
            field,
            level=0.0,
            binary_steps=config.binary_steps,
            inside_greater=False,
        )
        if not len(faces):
            raise ValueError("TSDF surface is empty; training output is preserved")
        write_mesh(path, vertices, faces)
        return {
            "exporter": "tsdf-adaptive",
            "vertices": len(vertices),
            "faces": len(faces),
            "grid_vertices": len(points),
            "tetrahedra": len(cells),
            "seed_gaussians": seeds,
            "truncation": config.truncation,
            "mesher": "adaptive tetrahedra; not uniform Open3D voxel fusion",
            "path": str(path),
        }

    def _open3d(self, pipeline, path, config):
        try:
            import open3d as o3d
        except ImportError as exc:
            raise RuntimeError(
                "install the mesh extra for Open3D TSDF; no exporter fallback is performed"
            ) from exc
        blocked = config.tsdf_backend == "open3d-surface-vbg"
        solid_grid = blocked and pipeline.method.name == "sof"
        stochastic_grid = blocked and pipeline.method.name == "gggs"
        if solid_grid and pipeline.config.render.filter_3d:
            # The training filter predates the final updates to the centers.
            pipeline.refresh_filter()
        if blocked:
            block_edge, threshold = (16, 3.) if solid_grid or stochastic_grid else (8, 0.)
            # Both tensor fusion paths keep depth in scene units.
            device = torch.device(pipeline.model.device)
            grid_device = o3d.core.Device(f"{device.type.upper()}:{device.index or 0}")
            volume = o3d.t.geometry.VoxelBlockGrid(
                attr_names=("tsdf", "weight"), attr_dtypes=(o3d.core.float32,) * 2,
                attr_channels=((1,), (1,)), voxel_size=config.voxel_size,
                block_resolution=block_edge, block_count=20000, device=grid_device,
            )
        else:
            volume = o3d.pipelines.integration.ScalableTSDFVolume(
                voxel_length=config.voxel_size,
                sdf_trunc=config.truncation,
                color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
            )
        progress_path = Path(path).parent / "export_progress.json"
        for completed, index in enumerate(pipeline.data.train_indices, 1):
            sample = pipeline.data.sample(index, pipeline.model.device)
            camera = sample["camera"]
            render = pipeline.render(camera)
            color = (render.rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            values = render.depth.squeeze(-1)
            if config.kind == "vcr-dtu":
                values = self._bounded_depth(pipeline, sample, values)
            depth = values.cpu().numpy().astype(np.float32)
            depth[render.alpha.squeeze(-1).cpu().numpy() < config.alpha_min] = 0
            depth[~np.isfinite(depth) | (depth <= 0)] = 0
            if config.mask_background:
                mask = sample["mask"].squeeze(-1).cpu().numpy()
                depth[mask < .5 if blocked or config.tsdf_backend == "open3d-surface" else mask <= 0] = 0
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.ascontiguousarray(color)),
                o3d.geometry.Image(np.ascontiguousarray(depth)),
                depth_scale=1.0,
                depth_trunc=config.depth_max,
                convert_rgb_to_intensity=False,
            )
            k = self.intrinsics(camera)
            if solid_grid or stochastic_grid or (config.tsdf_backend == "open3d-surface" and pipeline.method.name == "2dgs"):
                k = k.clone()
                k[0, 2], k[1, 2] = (camera.width - 1) / 2, (camera.height - 1) / 2
            intrinsic = o3d.camera.PinholeCameraIntrinsic(
                camera.width,
                camera.height,
                float(k[0, 0]),
                float(k[1, 1]),
                float(k[0, 2]),
                float(k[1, 2]),
            )
            pose = camera.world_to_camera.cpu().numpy()
            if blocked:
                frame = o3d.t.geometry.Image(o3d.core.Tensor(
                    np.asarray(rgbd.depth), dtype=o3d.core.float32, device=grid_device))
                calibration = o3d.core.Tensor(intrinsic.intrinsic_matrix, dtype=o3d.core.float64)
                extrinsic = o3d.core.Tensor(pose, dtype=o3d.core.float64)
                args = (frame, calibration, extrinsic, 1., config.depth_max,
                        config.truncation / config.voxel_size)
                blocks = volume.compute_unique_block_coordinates(*args)
                volume.integrate(blocks, *args)
            else:
                volume.integrate(rgbd, intrinsic, pose)
            atomic_json(
                progress_path,
                {
                    "stage": "FUSING",
                    "updated": timestamp(),
                    "completed_training_views": completed,
                    "total_training_views": len(pipeline.data.train_indices),
                    "last_view": camera.name,
                    "voxel_size": config.voxel_size,
                    "mask_background": config.mask_background,
                },
            )
        atomic_json(
            progress_path,
            {
                "stage": "MARCHING_CUBES",
                "updated": timestamp(),
                "completed_training_views": len(pipeline.data.train_indices),
            },
        )
        mesh = (volume.extract_triangle_mesh(weight_threshold=threshold).cpu().to_legacy() if blocked
                else volume.extract_triangle_mesh())
        if not solid_grid and (blocked or config.tsdf_backend == "open3d-surface"
                               or config.kind == "vcr-dtu") and len(mesh.triangles):
            labels, sizes, _ = mesh.cluster_connected_triangles()
            sizes = np.asarray(sizes)
            if stochastic_grid or config.kind == "vcr-dtu" or (
                pipeline.method.name == "2dgs" and getattr(getattr(pipeline, "config", None), "author_recipe", False)
            ):
                threshold = max(50, sizes.max())
            else:
                threshold = max(config.min_component_faces, np.sort(sizes)[-min(50, len(sizes))])
            mesh.remove_triangles_by_mask(sizes[np.asarray(labels)] < threshold)
            mesh.remove_unreferenced_vertices()
            mesh.remove_degenerate_triangles()
        vertices = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.triangles)
        if not len(faces):
            raise ValueError("Open3D TSDF surface is empty")
        write_mesh(path, vertices, faces)
        return {
            "exporter": "tsdf-open3d-vbg" if blocked else "tsdf-open3d",
            **({"block_resolution": block_edge, "weight_threshold": 3. if solid_grid or stochastic_grid else 0.,
                "device": str(grid_device)} if blocked else {}),
            "vertices": len(vertices),
            "faces": len(faces),
            "voxel_size": config.voxel_size,
            "truncation": config.truncation,
            "mask_background": config.mask_background,
            "depth_max": config.depth_max,
            "path": str(path),
        }


class VCRTSDFExporter(TSDFExporter):
    def export(self, pipeline, path, config):
        if config.kind != "vcr-dtu":
            return super().export(pipeline, path, config)
        if (pipeline.config.method != "vcrgaus" or pipeline.config.render.backend != "vcr-native"
                or len(pipeline.data.train_indices) != 49 or pipeline.data.config.downscale != 2):
            raise ValueError("vcr-dtu requires all 49 native scan24 training views at R2")
        # The DTU CPU recipe has no semantic channel. Its probability
        # threshold does not apply to the opacity of the composited splats.
        opt = replace(config, tsdf_backend="open3d", voxel_size=.004, truncation=.02,
                      depth_max=3., alpha_min=0., mask_background=True)
        report = super().export(pipeline, path, opt)
        report.update(exporter="vcr-dtu", training_views=49, component_selection="largest",
                      mask="training-alpha", alpha_min=0., scene_bounds="unit-box")
        return report

    def _bounded_depth(self, pipeline, sample, depth):
        from ..providers.torch.gaussian.reference import pixel_rays

        camera = sample["camera"]
        rays = pixel_rays(self.intrinsics(camera), width=camera.width, height=camera.height)
        pose = camera.camera_to_world
        world = (rays * depth[..., None]) @ pose[:3, :3].T + pose[:3, 3]
        relative = (world - pipeline._inside_trans) / pipeline._inside_scale
        foreground = sample["mask"].squeeze(-1) >= .5
        return torch.where(foreground & (relative.abs().amax(-1) < 1.), depth, 0.)

    def intrinsics(self, camera):
        from .vcr_renderer import centred_intrinsic

        return centred_intrinsic(camera)


exporters = ComponentRegistry("splatforge.exporters")
exporters.register("gof", GOFExporter)
exporters.register("tsdf", TSDFExporter)
exporters.register("ambisur-dtu", AmbiSuRDTUExporter)
exporters.register("vcr-tsdf", VCRTSDFExporter)
exporters.register("vcr-dtu", VCRTSDFExporter)


def _radegs_dtu_exporter():
    from .radegs_dtu import RaDeExporter
    return RaDeExporter()


exporters.register("radegs-dtu", _radegs_dtu_exporter)


def _milo_exporter():
    from .milo_export import MILoExporter
    return MILoExporter()


exporters.register("milo", _milo_exporter)


def _milo_dtu_exporter():
    from .milo_export import MILoDTUExporter
    return MILoDTUExporter()


exporters.register("milo-dtu", _milo_dtu_exporter)
exporters.register("milo-dtu-median", _milo_dtu_exporter)
exporters.register("milo-dtu-vbg", _milo_dtu_exporter)


@torch.no_grad()
def _stochastic_exporter():
    from .methods.stochastic_mesh import StochasticMesh
    return StochasticMesh()


exporters.register("sof", _stochastic_exporter)
exporters.register("gggs", _stochastic_exporter)


def _sdf_exporter():
    from .methods.joint_sdf import SDFMesh
    return SDFMesh()


exporters.register("gsdf", _sdf_exporter)


def export_pipeline(pipeline, output, config=None):
    config = config or pipeline.config.export
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = StorageManifest(output)

    def stage(name, **extra):
        atomic_json(
            output / "export_state.json",
            {"stage": name, "updated": timestamp(), **extra},
        )

    wait_for_capacity(pipeline.config, stage, check_gpu=False)
    kind = pipeline.method.exporter if config.kind in ("method", "mesh") else config.kind
    if config.kind != "mesh" or kind == "gaussians":
        representation = pipeline.save_representation(output)
        manifest.record(
            representation["path"], "FINAL", "trained scene representation", state="READY"
        )
    if kind == "gaussians":
        report = {"exporter": "gaussians", **representation}
    else:
        mesh_path = output / "mesh.ply"
        manifest.record(mesh_path, "FINAL", "reconstructed final mesh")
        stage("EXTRACTING", exporter=kind)
        try:
            report = exporters.get(kind)().export(pipeline, mesh_path, config)
        except BaseException as exc:
            stage("FAILED", exporter=kind, error=f"{type(exc).__name__}: {exc}")
            raise
        manifest.record(mesh_path, "FINAL", "reconstructed final mesh", state="READY")
    atomic_json(output / "export.json", report)
    stage("COMPLETE", **report)
    return report
