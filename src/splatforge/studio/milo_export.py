"""Optimized MILo zero set and the separate DTU regular-grid readout."""

import numpy as np
import torch

from ..mesh.io import write_mesh


class MILoExporter:
    @torch.no_grad()
    def export(self, pipeline, path, config):
        if not pipeline.mesh_state.active:
            raise ValueError('MILo export requires an optimized mesh state')
        mesh = pipeline.mesh_state(pipeline.model.means, pipeline.model.quats,
            pipeline.model.params['log_scales'])
        if not len(mesh.faces):
            raise ValueError('MILo optimized zero level set is empty; checkpoint is preserved')
        write_mesh(path, mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy())
        return {'exporter': 'milo-optimized-mesh', 'vertices': len(mesh.vertices),
            'faces': len(mesh.faces), 'pivot_gaussians': len(pipeline.mesh_state.pivot_ids),
            'tetrahedra': len(pipeline.mesh_state.cells), 'step': pipeline.completed_step,
            'topology_backend': pipeline.config.milo.topology_backend, 'path': str(path)}


def _dtu_view(pipeline, sample, *, median=False, depth_min=0.):
    camera = sample['camera']
    render = pipeline.render(camera)
    depth = (render.median_depth if median else render.depth)[..., 0]
    if not bool(torch.isfinite(depth).all()):
        raise FloatingPointError('MILo rendered nonfinite DTU depth')
    # Use the alpha plane of the training PNG, never the evaluation masks.
    keep = (sample['mask'][..., 0] >= .5) & (depth > 0) & (depth >= depth_min) & (depth < 8.)
    z = torch.where(keep, depth, 0.).float().contiguous().cpu().numpy()
    # Studio evaluates (u+.5, v+.5). Open3D evaluates (u, v).
    k = camera.K.clone()
    k[:2, 2] -= .5
    rgb = (render.rgb.clamp(0, 1)*255).byte().contiguous().cpu().numpy()
    return rgb, z, k.cpu().numpy()


class MILoDTUExporter:
    """Fuse rendered z on a regular grid using the project's RaDe-GS DTU units."""

    @torch.no_grad()
    def export(self, pipeline, path, config):
        if (config.kind not in ('milo-dtu', 'milo-dtu-median', 'milo-dtu-vbg') or pipeline.config.method != 'milo'
                or pipeline.config.render.backend != 'cuda-milo' or not pipeline.mesh_state.active):
            raise ValueError('milo-dtu requires a trained cuda-milo mesh checkpoint')
        return self._fuse_views(pipeline, path, config)

    @torch.no_grad()
    def _fuse_views(self, pipeline, path, config):
        blocked = config.kind == 'milo-dtu-vbg'
        median = blocked or config.kind == 'milo-dtu-median'
        data = pipeline.data
        if len(data.train_indices) != 49 or data.config.downscale != 2:
            raise ValueError('milo-dtu requires all 49 training views at R2')
        import open3d as o3d

        if blocked:
            grid = o3d.t.geometry.VoxelBlockGrid(
                attr_names=('tsdf', 'weight'), attr_dtypes=(o3d.core.float32,) * 2,
                attr_channels=((1,), (1,)), voxel_size=.002, block_resolution=16,
                block_count=10000, device=o3d.core.Device('CPU:0'))
        else:
            fusion = o3d.pipelines.integration
            grid = fusion.ScalableTSDFVolume(
                voxel_length=.002, sdf_trunc=.008, color_type=fusion.TSDFVolumeColorType.RGB8)
        for index in data.train_indices:
            sample = data.sample(index, pipeline.model.device)
            camera = sample['camera']
            rgb, z, k = _dtu_view(pipeline, sample, median=median, depth_min=1. if blocked else 0.)
            if not z.any():
                raise ValueError(f'No valid MILo depth for training view {index}')
            if blocked:
                depth = o3d.t.geometry.Image(o3d.core.Tensor.from_numpy(z))
                intrinsic = o3d.core.Tensor(k, dtype=o3d.core.float64)
                pose = o3d.core.Tensor(camera.world_to_camera.cpu().numpy(), dtype=o3d.core.float64)
                # Use depth in scene units and the standard Open3D fusion band.
                args = (depth, intrinsic, pose, 1., 8., 8.)
                blocks = grid.compute_unique_block_coordinates(*args)
                grid.integrate(blocks, *args)
                continue
            frame = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(rgb), o3d.geometry.Image(z), depth_scale=1.,
                depth_trunc=8., convert_rgb_to_intensity=False)
            intrinsic = o3d.camera.PinholeCameraIntrinsic(
                camera.width, camera.height, k[0, 0], k[1, 1], k[0, 2], k[1, 2])
            grid.integrate(frame, intrinsic, camera.world_to_camera.cpu().numpy())
        surface = (grid.extract_triangle_mesh(weight_threshold=3.).to_legacy() if blocked
                   else grid.extract_triangle_mesh())
        del grid
        labels, sizes, _ = surface.cluster_connected_triangles()
        if not len(sizes) or max(sizes) < 50:
            raise ValueError('No connected DTU surface with at least 50 triangles')
        before = len(surface.triangles)
        surface.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(labels)] < max(sizes))
        surface.remove_unreferenced_vertices()
        surface.remove_degenerate_triangles()
        xyz, tri = np.asarray(surface.vertices), np.asarray(surface.triangles)
        if not len(tri) or not np.isfinite(xyz).all():
            raise ValueError('MILo regular grid produced invalid geometry')
        write_mesh(path, xyz, tri)
        return dict(exporter=config.kind, path=str(path), step=pipeline.completed_step,
                    vertices=len(xyz), faces=len(tri), raw_faces=before, components=len(sizes),
                    training_views=len(data.train_indices), voxel_size=.002, truncation=.016 if blocked else .008,
                    depth_max=8., depth='median' if median else 'expected', mask='training-alpha', pixel_offset=.5,
                    component_selection='largest_triangle_count',
                    tsdf_backend='open3d-cpu-voxel-block-grid' if blocked else 'open3d',
                    **(dict(depth_min=1., block_resolution=16, weight_threshold=3.) if blocked else {}))
