"""Fuse rendered plane depths into a TNT evaluation mesh."""

from io import BytesIO
import json
from math import cos, radians

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .data import load_views
from .model import read_ply
from .render import Geometry, depth_normals, render, sh_colors


def scene_bounds(source, device):
    transforms = source / "transforms.json"
    if not transforms.exists():
        return None
    bounds = json.loads(transforms.read_text(encoding="utf-8")).get("aabb_range")
    if bounds is None:
        return None
    bounds = torch.tensor(bounds, dtype=torch.float32, device=device)
    if bounds.shape != (3, 2) or not torch.isfinite(bounds).all() or not (bounds[:, 1] > bounds[:, 0]).all():
        raise ValueError(f"Invalid aabb_range in {transforms}")
    return bounds


def integration_depth(result, view, bounds, recipe):
    _, rays = view.pixels()
    depth = result.depth
    normals = F.normalize(depth_normals(depth, rays).permute(1, 2, 0), dim=-1)
    cosine = (normals * F.normalize(rays, dim=-1)).sum(-1).abs()
    valid = (cosine >= cos(radians(recipe.grazing_angle))) & torch.isfinite(depth)
    valid &= (depth > 0) & (depth < recipe.mesh_far)
    if bounds is not None:
        world = (rays * depth[..., None] - view.translation) @ view.rotation
        valid &= ((bounds[:, 0] <= world) & (world <= bounds[:, 1])).all(dim=-1)
    return (torch.where(valid, depth, 0.0).cpu().numpy() * 1000).astype(np.uint16)


def _image_rgb(rgb):
    # Preserve the color path of the reference TNT extraction.
    quantized = (rgb.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    stream = BytesIO()
    Image.fromarray(quantized).save(stream, format="jpeg", quality=95)
    stream.seek(0)
    with Image.open(stream) as image:
        return np.array(image)


@torch.no_grad()
def extract(source, model, output, recipe, device, *, images="images", raster_backend=None, sh_degree=3):
    import open3d as o3d

    if output.exists():
        raise FileExistsError(output)
    backend = raster_backend or ("cuda" if device.type == "cuda" else "torch")
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    params = read_ply(model, device)
    views, _ = load_views(source, recipe, device, images)
    geometry = Geometry.from_parameters(params)
    geometry.opacity[-geometry.means[:, 1] > recipe.max_height] = 0
    bounds = scene_bounds(source, device)
    voxel = float((bounds[:, 1] - bounds[:, 0]).amax()) / recipe.voxel_resolution if bounds is not None else recipe.voxel_size
    tsdf = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel, sdf_trunc=recipe.tsdf_truncation * voxel,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    frames = 0
    print(f"Fusing {len(views)} views at voxel {voxel:.7f}, truncation {recipe.tsdf_truncation:g} voxels",
          flush=True)
    for view in views:
        rgb = sh_colors(geometry.means, params["dc"], params["rest"], view.center, sh_degree)
        drawn = render(geometry, view, recipe, colors=rgb, backend=backend)
        depth = integration_depth(drawn, view, bounds, recipe)
        if not depth.any():
            continue
        color = _image_rgb(drawn.rgb)
        frame = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(color), o3d.geometry.Image(depth), depth_scale=1000.0,
            depth_trunc=recipe.mesh_far, convert_rgb_to_intensity=False,
        )
        intrinsic = o3d.camera.PinholeCameraIntrinsic(view.width, view.height, view.fx, view.fy,
                                                        view.width / 2, view.height / 2)
        tsdf.integrate(frame, intrinsic, view.extrinsic().cpu().numpy().astype(np.float64))
        frames += 1
    mesh = tsdf.extract_triangle_mesh()
    if not frames or not len(mesh.triangles):
        raise RuntimeError("TSDF extraction produced an empty surface.")
    labels, sizes, _ = mesh.cluster_connected_triangles()
    sizes = np.asarray(sizes)
    by_size = np.sort(sizes)[::-1]
    lower = max(50, by_size[min(recipe.clusters, len(by_size)) - 1])
    upper = by_size[min(recipe.cluster_start, len(by_size)) - 1]
    count = sizes[np.asarray(labels)]
    mesh.remove_triangles_by_mask((count < lower) | (count > upper))
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    if not len(mesh.triangles):
        raise RuntimeError("The TSDF cluster filter removed the entire surface.")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.ply")
    if not o3d.io.write_triangle_mesh(str(temporary), mesh):
        raise OSError(f"Could not save mesh to {output}")
    temporary.replace(output)
    print(f"Saved {output} with {len(mesh.vertices)} vertices and {len(mesh.triangles)} triangles",
          flush=True)
