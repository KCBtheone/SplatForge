"""Generate depth/confidence priors and a COLMAP-aligned seed cloud with DA3."""

import json
from random import Random

import numpy as np
import torch
from PIL import Image

from .data import _poses, _rotation, colmap_root


def _fit_similarity(source, target):
    x = source - source.mean(0)
    y = target - target.mean(0)
    u, singular, vh = np.linalg.svd(y.T @ x)
    signs = np.array([1.0, 1.0, np.linalg.det(u @ vh)])
    rotation = (u * signs) @ vh
    energy = np.square(x).sum()
    if energy <= 1e-12:
        raise ValueError("Camera positions do not determine a similarity transform.")
    scale = (singular * signs).sum() / energy
    translation = target.mean(0) - scale * (rotation @ source.mean(0))
    return scale * rotation, translation


def align_centers(predicted, registered, *, threshold=0.05, iterations=20_000):
    if len(predicted) < 3:
        raise ValueError("At least three registered images are required to make an aligned seed cloud.")
    rng = np.random.default_rng(42)
    best = np.empty(0, np.int64)
    for _ in range(iterations):
        trio = rng.choice(len(predicted), 3, replace=False)
        try:
            linear, offset = _fit_similarity(predicted[trio], registered[trio])
        except (ValueError, np.linalg.LinAlgError):
            continue
        mismatch = np.linalg.norm(predicted @ linear.T + offset - registered, axis=1)
        inliers = np.flatnonzero(mismatch < threshold)
        if len(inliers) > len(best):
            best = inliers
            if len(best) == len(predicted):
                break
    if len(best) < 3:
        raise ValueError("DA3 camera centers could not be aligned to the registered COLMAP cameras.")
    linear, offset = _fit_similarity(predicted[best], registered[best])
    return linear, offset, len(best)


def _write_seed(output, images, depth, confidence, intrinsics, pose, registered):
    from plyfile import PlyData, PlyElement

    rotations = pose[:, :3, :3]
    translation = pose[:, :3, 3]
    centers = -(rotations.transpose(0, 2, 1) @ translation[..., None]).squeeze(2)
    linear, offset, inliers = align_centers(centers, registered)
    score = np.concatenate([frame.ravel() for frame in confidence])
    percentile = np.percentile(score, 20)
    eligible = np.flatnonzero((score >= percentile) & np.isfinite(score))
    rng = np.random.default_rng(42)
    selected = np.sort(rng.choice(eligible, min(500_000, len(eligible)), replace=False))
    vertex = np.empty(len(selected), dtype=[(key, "<f4") for key in ("x", "y", "z")] +
                      [(key, "u1") for key in ("red", "green", "blue")])
    cursor, prefix = 0, 0
    for index, frame in enumerate(depth):
        end = int(np.searchsorted(selected, prefix + frame.size))
        rows, cols = np.unravel_index(selected[cursor:end] - prefix, frame.shape)
        prefix += frame.size
        if end == cursor:
            continue
        rays = np.stack((cols, rows, np.ones_like(cols)), axis=-1) @ np.linalg.inv(intrinsics[index]).T
        camera_points = frame[rows, cols, None] * rays
        world = (camera_points - translation[index]) @ rotations[index]
        xyz = world @ linear.T + offset
        with Image.open(images[index]) as image:
            color = np.array(image.convert("RGB").resize(frame.shape[::-1], Image.Resampling.BICUBIC))[rows, cols]
        for axis, key in enumerate(("x", "y", "z")):
            vertex[key][cursor:end] = xyz[:, axis]
        for axis, key in enumerate(("red", "green", "blue")):
            vertex[key][cursor:end] = color[:, axis]
        cursor = end
    if len(vertex) < 4:
        raise ValueError("Too few confident depth samples for point initialization.")
    PlyData([PlyElement.describe(vertex, "vertex")]).write(output / "seed.ply")
    transform = np.eye(4)
    transform[:3, :3] = linear
    transform[:3, 3] = offset
    (output / "trans.json").write_text(json.dumps({
        "scale": float(np.linalg.norm(linear[0])),
        "T_matrix_scene2_from_scene1": transform.tolist(),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Aligned {inliers}/{len(images)} camera centers and exported {len(vertex)} seed points", flush=True)


@torch.inference_mode()
def prepare(source, output, weights, device, *, images="images"):
    from depth_anything_3.api import DepthAnything3

    records = list(_poses(colmap_root(source)))
    Random(42).shuffle(records)
    names = [source / images / filename for filename, _, _ in records]
    registered = np.stack([-_rotation(pose[:4]).T @ np.asarray(pose[4:]) for _, _, pose in records])
    if len(names) < 3 or len({path.name for path in names}) != len(names):
        raise ValueError("Expected unique file names for at least three registered images.")
    for name in names:
        if not name.is_file():
            raise FileNotFoundError(name)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    torch.manual_seed(42)
    model = DepthAnything3.from_pretrained(weights).to(device).eval()
    output.mkdir(parents=True, exist_ok=False)
    depth_folder = output / "estimated_depths"
    conf_folder = output / "estimated_confs"
    depth_folder.mkdir()
    conf_folder.mkdir()
    intrinsics, poses, depths, confidences = [], [], [], []
    for start in range(0, len(names), 450):
        paths = names[start:start + 450]
        guess = model.inference([str(path) for path in [names[0], *paths]])
        for index, path in enumerate(paths, start=1):
            # Store the depth in DA3 units after the reference's fixed 2.5 calibration.
            # The trainer converts it to COLMAP units with the fitted Sim(3) scale.
            depth = np.asarray(guess.depth[index], dtype=np.float32) * 2.5
            conf = np.asarray(guess.conf[index], dtype=np.float32).copy()
            if not (depth.ndim == 2 and depth.shape == conf.shape
                    and np.isfinite(depth).all() and np.isfinite(conf).all() and (depth > 0).any()):
                raise ValueError(f"Invalid DA3 output for {path.name}")
            pose = np.array(guess.extrinsics[index][:3, :4], dtype=np.float64)
            pose[:, 3] *= 2.5
            intrinsics.append(np.asarray(guess.intrinsics[index], dtype=np.float64))
            poses.append(pose)
            np.save(depth_folder / (path.name + ".npy"), depth)
            np.save(conf_folder / (path.name + ".npy"), conf)
            depths.append(depth)
            confidences.append(conf)
        print(f"Prepared {start + len(paths)}/{len(names)} depth/confidence pairs", flush=True)
    _write_seed(output, names, depths, confidences, intrinsics, np.stack(poses), registered)
