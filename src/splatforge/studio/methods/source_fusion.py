"""Fuse source-camera Gaussian depths into the surface used by SoftGS."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ..cameras import Camera
from ..config import RenderConfig
from ..renderers import GaussianView, TorchRenderer


@torch.no_grad()
def fuse(camera_file, model, device):
    import open3d as o3d
    from scipy.spatial.transform import Rotation

    ply, points, logs, frames = model
    rows = ply["vertex"].data

    def tensor(value):
        return torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)).to(
            device
        )

    q = Rotation.from_matrix(frames).as_quat()[:, [3, 0, 1, 2]]
    view = GaussianView(
        tensor(points),
        tensor(q),
        tensor(np.exp(logs)),
        tensor(rows["opacity"]).sigmoid(),
        tensor(np.column_stack([rows[f"f_dc_{i}"] for i in range(3)]))[:, None],
        0,
    )
    metadata = json.loads(Path(camera_file).read_text(encoding="utf-8"))
    records = metadata["frames"]
    if not records or not 0 < metadata["camera_angle_x"] < np.pi:
        raise ValueError(
            "Source transforms require camera frames and a valid field of view"
        )
    if "w" in metadata and "h" in metadata:
        w, h = int(metadata["w"]), int(metadata["h"])
    else:
        image = Path(camera_file).parent / records[0]["file_path"]
        with Image.open(image if image.suffix else image.with_suffix(".png")) as img:
            w, h = img.size
    original_w, original_h = w, h
    scale = min(1.0, 512 / max(w, h))
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    focal = original_w / (2 * np.tan(metadata["camera_angle_x"] / 2))
    fx, fy = focal * w / original_w, focal * h / original_h
    K = np.array([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]])
    diagonal = np.linalg.norm(np.ptp(points, axis=0))
    voxel = diagonal / 256
    intrinsic = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, w / 2, h / 2)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel, 4 * voxel, o3d.pipelines.integration.TSDFVolumeColorType.NoColor
    )
    renderer = TorchRenderer(RenderConfig(background=(0.0, 0.0, 0.0)), mode="ewa")
    for i in np.linspace(0, len(records) - 1, min(64, len(records)), dtype=int):
        pose = np.array(records[i]["transform_matrix"], dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Invalid source camera pose")
        pose[:3, 1:3] *= -1
        extrinsic = np.linalg.inv(pose)
        maps = renderer.render(view, Camera(tensor(K), tensor(extrinsic), w, h))
        depth = (
            torch.where(maps.alpha[..., 0] > 0.5, maps.depth[..., 0], 0.0)
            .contiguous()
            .cpu()
            .numpy()
        )
        if not (depth > 0).any():
            continue
        color = o3d.geometry.Image(np.zeros((h, w, 3), np.uint8))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color,
            o3d.geometry.Image(depth),
            depth_scale=1.0,
            depth_trunc=float(depth.max()) + diagonal,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsic, extrinsic)
    mesh = volume.extract_triangle_mesh()
    return np.asarray(mesh.vertices), np.asarray(mesh.triangles)
