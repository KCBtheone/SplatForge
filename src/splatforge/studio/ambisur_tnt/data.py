"""Read a prepared COLMAP scene without writing to the dataset."""

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
import json
from math import isfinite
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .recipe import Recipe


def unpack(stream, layout):
    record = struct.Struct("<" + layout)
    return record.unpack(stream.read(record.size))


def colmap_root(root):
    for relative in ("sparse/0", "colmap/sparse/0", "sparse"):
        folder = root / relative
        if (folder / "images.bin").is_file() or (folder / "images.txt").is_file():
            return folder
    raise FileNotFoundError(f"No COLMAP model in {root}")


def _cameras(folder):
    if (folder / "cameras.bin").is_file():
        with (folder / "cameras.bin").open("rb") as stream:
            count, = unpack(stream, "Q")
            for _ in range(count):
                identifier, model, width, height = unpack(stream, "iiQQ")
                if model == 0:
                    focal, _, _ = unpack(stream, "3d")
                    yield identifier, width, height, focal, focal
                elif model == 1:
                    fx, fy, _, _ = unpack(stream, "4d")
                    yield identifier, width, height, fx, fy
                else:
                    raise ValueError("Undistort COLMAP images to PINHOLE before training.")
    else:
        for row in (folder / "cameras.txt").read_text(encoding="utf-8").splitlines():
            if not row.strip() or row.startswith("#"):
                continue
            identifier, model, width, height, focal, second, *_ = row.split()
            if model not in ("SIMPLE_PINHOLE", "PINHOLE"):
                raise ValueError("Undistort COLMAP images to PINHOLE before training.")
            yield int(identifier), int(width), int(height), float(focal), float(second if model == "PINHOLE" else focal)


def _poses(folder):
    if (folder / "images.bin").is_file():
        with (folder / "images.bin").open("rb") as stream:
            count, = unpack(stream, "Q")
            for _ in range(count):
                _, *pose, camera = unpack(stream, "i7di")
                name = bytearray()
                while (character := stream.read(1)) != b"\0":
                    if not character:
                        raise EOFError("Incomplete COLMAP image record.")
                    name += character
                tracks, = unpack(stream, "Q")
                stream.seek(24 * tracks, 1)
                yield name.decode("utf-8"), camera, pose
    else:
        with (folder / "images.txt").open(encoding="utf-8") as stream:
            for row in stream:
                if not row.strip() or row.startswith("#"):
                    continue
                fields = row.strip().split(maxsplit=9)
                yield fields[9], int(fields[8]), [float(value) for value in fields[1:8]]
                next(stream, None)


def _rotation(quaternion):
    w, x, y, z = np.asarray(quaternion) / np.linalg.norm(quaternion)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * cross @ (w * np.eye(3) + cross)


@lru_cache(maxsize=8)
def pixel_geometry(width, height, fx, fy, device):
    y, x = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32),
                          torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
    pixels = torch.stack((x, y), dim=-1)
    rays = torch.stack(((x - width / 2) / fx, (y - height / 2) / fy, torch.ones_like(x)), dim=-1)
    return pixels, rays


@dataclass(eq=False)
class View:
    uid: int
    name: str
    image: Path
    width: int
    height: int
    fx: float
    fy: float
    rotation: torch.Tensor
    translation: torch.Tensor
    center: torch.Tensor
    neighbors: tuple = ()

    def pixels(self):
        return pixel_geometry(self.width, self.height, self.fx, self.fy, self.rotation.device)

    def intrinsic(self, scale=1.0):
        return self.rotation.new_tensor([
            [self.fx / scale, 0, self.width / (2 * scale)],
            [0, self.fy / scale, self.height / (2 * scale)],
            [0, 0, 1],
        ])

    def extrinsic(self):
        matrix = torch.eye(4, dtype=self.rotation.dtype, device=self.rotation.device)
        matrix[:3, :3] = self.rotation
        matrix[:3, 3] = self.translation
        return matrix


def load_views(root: Path, recipe: Recipe, device, images="images"):
    folder = colmap_root(root)
    calibrations = {key: values for key, *values in _cameras(folder)}
    poses = sorted(_poses(folder), key=lambda row: Path(row[0]).name.split(".")[0])
    split_file = root / "split.json"
    split = set(json.loads(split_file.read_text(encoding="utf-8"))["train"]) if split_file.is_file() else None
    views = []
    for filename, camera, pose in poses:
        image = root / images / Path(filename).name
        name = image.name.split(".")[0]
        if split is not None and name not in split:
            continue
        if not image.is_file():
            raise FileNotFoundError(image)
        raw_width, raw_height, fx, fy = calibrations[camera]
        with Image.open(image) as frame:
            width, height = (round(size / recipe.resolution) for size in frame.size)
        if min(width, height) < 3:
            raise ValueError(f"Image too small after downsampling: {image}")
        rotation = torch.as_tensor(_rotation(pose[:4]), dtype=torch.float32, device=device)
        translation = torch.tensor(pose[4:], dtype=torch.float32, device=device)
        center = -(rotation.T @ translation)
        views.append(View(len(views), name, image, width, height, fx * width / raw_width,
                          fy * height / raw_height, rotation, translation, center))
    if not views:
        raise ValueError(f"No registered training images in {root}")
    centers = torch.stack([view.center for view in views]).cpu().numpy()
    forwards = torch.stack([view.rotation[2] for view in views]).cpu().numpy()
    for index, view in enumerate(views):
        distance = np.linalg.norm(centers - centers[index], axis=1)
        angle = np.degrees(np.arccos(np.clip(forwards @ forwards[index], -1, 1)))
        allowed = ((distance > recipe.neighbor_min_distance) &
                   (distance < recipe.neighbor_max_distance) &
                   (angle < recipe.neighbor_max_angle))
        order = np.lexsort((angle, distance))
        view.neighbors = tuple(int(i) for i in order[allowed[order]][:recipe.neighbor_count])
    return views, float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1)


def load_initial_points(root, initial_ply=None):
    if initial_ply is not None:
        from plyfile import PlyData

        vertex = PlyData.read(initial_ply)["vertex"]
        stack = lambda names: np.stack([vertex[name] for name in names], axis=-1)
        return stack(("x", "y", "z")), stack(("red", "green", "blue")).astype(np.float32) / 255
    aligned = root / "sparse_da3_aligned" / "0" / "points3D.bin"
    if not aligned.is_file():
        raise FileNotFoundError(f"Expected aligned seed cloud at {aligned} or set data.initial_ply.")
    with aligned.open("rb") as stream:
        count, = unpack(stream, "Q")
        points = np.empty((count, 3), np.float32)
        colors = np.empty_like(points)
        for index in range(count):
            _, *values = unpack(stream, "Q3d3BdQ")
            points[index] = values[:3]
            colors[index] = values[3:6]
            stream.seek(8 * values[-1], 1)
    return points, colors / 255


def prior_paths(root, view):
    return tuple(root / directory / (view.image.name + ".npy")
                 for directory in ("estimated_depths", "estimated_confs"))


def prior_depth_scale(root):
    for path in (root / "trans.json", root / "sparse_da3_aligned" / "0" / "trans.json"):
        if path.is_file():
            value = float(json.loads(path.read_text(encoding="utf-8"))["scale"])
            if not isfinite(value) or value <= 0:
                raise ValueError(f"Invalid metric depth scale in {path}")
            return value
    return 1.0


class FrameCache:
    def __init__(self, root, recipe, device):
        self.root = root
        self.recipe = recipe
        self.device = device
        self.depth_scale = prior_depth_scale(root) if recipe.depth_weight or recipe.sh_weight else 1.0
        free = torch.cuda.mem_get_info(device.index)[0] if device.type == "cuda" else 2 << 30
        # At R2 the 383 Caterpillar views need 4.54 GiB including full-size
        # LNCC images. A smaller cap evicts most views before their next use.
        self.budget = min(6 << 30, free // 3)
        self.size = 0
        self.entries = OrderedDict()

    def _read(self, path, width, height):
        with Image.open(path) as source:
            frame = source.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
            return torch.from_numpy(np.array(frame)).to(self.device).permute(2, 0, 1)

    def get(self, view, kind):
        key = (view.uid, kind)
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key]
        if kind == "rgb":
            result = self._read(view.image, view.width, view.height)
        elif kind == "gray":
            scale = self.recipe.ncc_scale
            image = self._read(view.image, int(view.width / scale), int(view.height / scale)).float() / 255
            result = (image * image.new_tensor([0.299, 0.587, 0.114])[:, None, None]).sum(dim=0)
        else:
            depth, confidence = (torch.from_numpy(np.load(path).astype(np.float32)).to(self.device)
                                 for path in prior_paths(self.root, view))
            depth = depth * self.depth_scale
            depth, confidence = [F.interpolate(image.reshape(1, 1, *image.shape[-2:]),
                                                (view.height, view.width), mode="bilinear",
                                                align_corners=True)[0, 0]
                                 for image in (depth, confidence)]
            if not bool(torch.isfinite(depth).all() & torch.isfinite(confidence).all()):
                raise ValueError(f"Non-finite metric prior for {view.image.name}")
            cutoff = torch.quantile(confidence.flatten(), self.recipe.depth_confidence_quantile)
            result = (depth, confidence >= cutoff)
        tensors = result if isinstance(result, tuple) else (result,)
        size = sum(value.numel() * value.element_size() for value in tensors)
        if size <= self.budget:
            while self.entries and self.size + size > self.budget:
                _, evicted = self.entries.popitem(last=False)
                for tensor in evicted if isinstance(evicted, tuple) else (evicted,):
                    self.size -= tensor.numel() * tensor.element_size()
            self.entries[key] = result
            self.size += size
        return result
