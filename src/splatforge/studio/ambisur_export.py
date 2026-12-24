"""Explicit AmbiSuR scan24 DTU surface readout from a trained Studio model."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..mesh.io import write_mesh


def _quantized_depth(depth, image_path):
    """Fuse the training image's resized opacity mask and quantized camera z."""
    height, width = depth.shape
    with Image.open(image_path) as image:
        if "A" not in image.getbands():
            raise ValueError("The AmbiSuR scan24 export requires the original RGBA views")
        opacity = np.asarray(image.getchannel("A").resize((width, height)))
    if not np.isfinite(depth).all():
        raise FloatingPointError("AmbiSuR returned non-finite plane depth")
    use = (opacity >= 128) & (depth > 0) & (depth <= 5.)
    return (np.where(use, depth, 0.) * 1000.).astype(np.uint16)


def _dominant_surface(mesh):
    labels, counts, _ = mesh.cluster_connected_triangles()
    if not len(counts) or max(counts) < 50:
        raise ValueError("No connected AmbiSuR surface with at least 50 triangles")
    sizes = np.asarray(counts)
    # Equal largest components share the same size threshold.
    discard = sizes[np.asarray(labels)] < sizes.max()
    mesh.remove_triangles_by_mask(discard)
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    return len(counts)


class AmbiSuRDTUExporter:
    @torch.no_grad()
    def export(self, pipeline, path, config):
        if (pipeline.config.method != "ambisur" or not getattr(pipeline.config, "author_recipe", False)
                or config.kind != "ambisur-dtu" or not pipeline.renderer.shared_ambiguity):
            raise ValueError("Select ambisur-dtu with the AmbiSuR author training recipe")
        data = pipeline.data
        if len(data.train_indices) != 49 or data.config.downscale != 2:
            raise ValueError("Expected all 49 DTU R2 training views")
        import open3d as o3d

        fusion = o3d.pipelines.integration
        volume = fusion.ScalableTSDFVolume(
            voxel_length=.002, sdf_trunc=.004, color_type=fusion.TSDFVolumeColorType.RGB8
        )
        for index in data.train_indices:
            camera = data.sample(index, pipeline.model.device)["camera"]
            frame = data.frames[index]
            if (camera.width, camera.height) != (777, 581):
                raise ValueError("Unexpected scan24 camera resolution")
            # The training renderer reconstructs z along the integer pixel ray.
            # Open3D consumes the same principal point without the Studio half-pixel shift.
            rendering = pipeline.author_render(camera)
            z = _quantized_depth(rendering.depth[..., 0].cpu().numpy(), frame.image)
            color = (rendering.rgb.clamp(0., 1.) * 255).to(torch.uint8).contiguous().cpu().numpy()
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(color), o3d.geometry.Image(z),
                depth_scale=1000., depth_trunc=5., convert_rgb_to_intensity=False,
            )
            k = camera.K.cpu().numpy()
            pinhole = o3d.camera.PinholeCameraIntrinsic(
                camera.width, camera.height, k[0, 0], k[1, 1], k[0, 2], k[1, 2]
            )
            volume.integrate(rgbd, pinhole, camera.world_to_camera.cpu().numpy())
        mesh = volume.extract_triangle_mesh()
        del volume
        raw_faces = len(mesh.triangles)
        components = _dominant_surface(mesh)
        if not len(mesh.triangles):
            raise ValueError("The connected AmbiSuR mesh is empty")
        write_mesh(Path(path), np.asarray(mesh.vertices), np.asarray(mesh.triangles))
        return dict(
            exporter="ambisur-dtu", path=str(path), vertices=len(mesh.vertices),
            faces=len(mesh.triangles), raw_faces=raw_faces, components=components,
            voxel_size=.002, truncation=.004, depth_max=5., depth_scale=1000.,
            mask_background=True, training_views=len(data.train_indices),
            depth_rays="integer", component_selection="largest_triangle_count",
        )
