"""Mesh-bound Gaussian refinement using the Studio training loop."""

import json
from pathlib import Path
import math

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree
import torch
from torch import nn
import torch.nn.functional as F

from ...mesh.formats import read_mesh
from ...mesh.io import write_gaussians
from ..cameras import Camera
from ..data import Frame, ParsedScene, parsers
from ..native_kernels import bound_centers
from ..pipeline import GaussianPipeline


def _gaussian_ply(settings):
    path = Path(settings.checkpoint)
    return (
        path
        if path.is_file()
        else path
        / "point_cloud"
        / f"iteration_{settings.initial_iteration}"
        / "point_cloud.ply"
    )


def checkpoint_scene(root, settings):
    if settings.sugar_dtu:
        # The bound refinement initializes both geometry and radiance from the
        # colored surface. Only cameras are used from the vanilla run.
        ply = PlyData.read(str(settings.surface), known_list_len={"face": {"vertex_indices": 3}})["vertex"].data
        if not {"red", "green", "blue"}.issubset(ply.dtype.names):
            raise ValueError("SuGaR DTU needs a colored triangle mesh")
        colors = np.column_stack([ply[k] for k in ("red", "green", "blue")]) / 255.
    else:
        ply = PlyData.read(str(_gaussian_ply(settings)))["vertex"].data
        colors = (
            np.column_stack([ply[f"f_dc_{c}"] for c in range(3)]) * 0.28209479177387814
            + 0.5
        ).clip(0, 1)
    points = np.column_stack([ply[c] for c in "xyz"]).astype(np.float32)
    source = Path(settings.checkpoint)
    if source.is_file() and source.parent.parent.name == "point_cloud":
        source = source.parents[2]
    cameras = (source.parent if source.is_file() else source) / "cameras.json"
    if settings.sugar_dtu and not cameras.is_file():
        raise FileNotFoundError(f"SuGaR DTU needs the checkpoint camera file {cameras}")
    if not cameras.exists():
        from ..data import parse_colmap

        frames = parse_colmap(root, settings).frames
    else:
        frames = []
        for record in json.loads(cameras.read_text(encoding="utf-8")):
            name = record["img_name"]
            image = root / settings.images / name
            if not image.is_file():
                choices = list(image.parent.glob(image.name + ".*"))
                if len(choices) != 1:
                    raise ValueError(f"Cannot resolve image for camera {name}")
                image = choices[0]
            w, h = record["width"], record["height"]
            K = torch.tensor(
                [[record["fx"], 0, w / 2], [0, record["fy"], h / 2], [0, 0, 1]],
                dtype=torch.float32,
            )
            pose = torch.eye(4)
            pose[:3, :3] = torch.tensor(record["rotation"])
            pose[:3, 3] = torch.tensor(record["position"])
            frames.append(
                Frame(Camera(K, pose.inverse(), w, h, name), image, None, None)
            )
    return ParsedScene(frames, points, colors.astype(np.float32))


parsers.register("bound-input", checkpoint_scene)


def barycentric(count, like):
    if count == 1:
        return like.new_full((1, 3), 1 / 3)
    large = {3: 0.5, 4: 2 / 3, 6: 2 / 3}[count]
    base = torch.full((3, 3), (1 - large) / 2, device=like.device, dtype=like.dtype)
    base.fill_diagonal_(large)
    if count == 4:
        return torch.cat((like.new_full((1, 3), 1 / 3), base))
    if count == 6:
        other = like.new_full((3, 3), 5 / 12)
        other.fill_diagonal_(1 / 6)
        return torch.cat((base, other))
    return base


def matrix_quaternions(m):
    """Quaternion wxyz using the largest diagonal candidate, including pi rotations."""
    a, b, c = m.diagonal(dim1=-2, dim2=-1).unbind(-1)
    diag = torch.stack((1 + a + b + c, 1 + a - b - c, 1 - a + b - c, 1 - a - b + c), -1)
    x, y, z = (
        m[..., 2, 1] - m[..., 1, 2],
        m[..., 0, 2] - m[..., 2, 0],
        m[..., 1, 0] - m[..., 0, 1],
    )
    u, v, w = (
        m[..., 1, 0] + m[..., 0, 1],
        m[..., 2, 0] + m[..., 0, 2],
        m[..., 2, 1] + m[..., 1, 2],
    )
    rows = torch.stack(
        (
            torch.stack((diag[..., 0], x, y, z), -1),
            torch.stack((x, diag[..., 1], u, v), -1),
            torch.stack((y, u, diag[..., 2], w), -1),
            torch.stack((z, v, w, diag[..., 3]), -1),
        ),
        -2,
    )
    which = diag.argmax(-1)
    return F.normalize(
        rows.gather(-2, which[..., None, None].expand(*which.shape, 1, 4)).squeeze(-2),
        dim=-1,
    )


def _check_faces(triangles):
    a, b = (triangles[:, 1:] - triangles[:, :1]).unbind(1)
    area = torch.linalg.cross(a, b).norm(dim=-1)
    tolerance = torch.finfo(area.dtype).eps * a.norm(dim=-1) * b.norm(dim=-1)
    if not len(area) or not torch.isfinite(area).all() or (area <= tolerance).any():
        raise ValueError("Mesh needs finite, nondegenerate triangles")


class BoundGaussians(nn.Module):
    def __init__(self, config, points, colors, *, thickness=1e-6):
        super().__init__()
        self.native_cuda = config.render.native_cuda
        mesh = read_mesh(config.data.surface)
        self.vertices = nn.Parameter(
            torch.as_tensor(
                mesh.vertices.copy(), device=points.device, dtype=points.dtype
            )
        )
        self.register_buffer(
            "faces",
            torch.as_tensor(mesh.faces.copy(), device=points.device, dtype=torch.long),
        )
        self.register_buffer(
            "weights", barycentric(config.data.gaussians_per_triangle, points)
        )
        self.register_buffer("active_sh_degree", torch.tensor(0, device=points.device))
        tri = self.vertices.detach()[self.faces]
        _check_faces(tri)
        shortest_edge = (tri - tri.roll(1, dims=1)).norm(dim=-1).amin(dim=1)
        sqrt3 = math.sqrt(3)
        packing_radius = {
            1: 1 / (2 * sqrt3),
            3: 1 / (2 * (1 + sqrt3)),
            4: 1 / (4 * sqrt3),
            6: 1 / (4 + 2 * sqrt3),
        }
        size = (
            (shortest_edge * packing_radius[len(self.weights)])
            .clamp_min(1e-7)
            .repeat_interleave(len(self.weights))
        )
        self.register_buffer("thickness", size.new_full((len(size), 1), thickness))
        self.log_radii = nn.Parameter(size.log()[:, None].repeat(1, 2))
        if config.data.sugar_dtu:
            direction = torch.stack((torch.ones_like(size), torch.zeros_like(size)), dim=-1)
            self.angle = nn.Parameter(direction)
        else:
            self.angle = nn.Parameter(torch.zeros_like(size))
        self.opacity = nn.Parameter(
            torch.full_like(
                size, math.log(config.model.opacity / (1 - config.model.opacity))
            )
        )
        vertex_rgb = None
        if Path(config.data.surface).suffix.lower() == ".ply":
            kwargs = {"known_list_len": {"face": {"vertex_indices": 3}}} if config.data.sugar_dtu else {}
            rows = PlyData.read(str(config.data.surface), **kwargs)["vertex"].data
            if {"red", "green", "blue"}.issubset(rows.dtype.names):
                channels = []
                for channel in ("red", "green", "blue"):
                    values = rows[channel]
                    scale = (
                        np.iinfo(values.dtype).max
                        if np.issubdtype(values.dtype, np.integer)
                        else 1.0
                    )
                    channels.append(values / scale)
                rgb = np.column_stack(channels)
                if not np.isfinite(rgb).all() or (rgb < 0).any() or (rgb > 1).any():
                    raise ValueError(
                        "Mesh colors must be finite RGB values in the channel range"
                    )
                vertex_rgb = points.new_tensor(rgb)
        if vertex_rgb is None:
            indices = cKDTree(points.detach().cpu()).query(
                self.vertices.detach().cpu()
            )[1]
            vertex_rgb = colors[indices]
        initial_rgb = (self.weights @ vertex_rgb[self.faces]).reshape(-1, 3)
        coeff = points.new_zeros((len(size), (config.model.sh_degree + 1) ** 2, 3))
        coeff[:, 0] = (initial_rgb - 0.5) / 0.28209479177387814
        self.sh_dc = nn.Parameter(coeff[:, :1].contiguous())
        self.sh_rest = nn.Parameter(coeff[:, 1:].contiguous())
        neighbors, aligned = self._normal_pairs(self.faces)
        self.register_buffer("neighbors", neighbors)
        self.register_buffer("aligned_edges", aligned, persistent=False)

    @staticmethod
    def _normal_pairs(faces):
        # Record how each triangle traverses the shared edge. This lets the
        # normal loss measure a fold independently of the input face winding.
        incident = {}
        pairs, aligned = [], []
        for index, (a, b, c) in enumerate(faces.cpu().tolist()):
            for start, end in ((a, b), (b, c), (c, a)):
                forward = start < end
                edge = (start, end) if forward else (end, start)
                others = incident.setdefault(edge, [])
                for other, direction in others:
                    pairs.append((other, index))
                    aligned.append(direction == forward)
                others.append((index, forward))
        return (
            faces.new_tensor(pairs).reshape(-1, 2),
            torch.tensor(aligned, device=faces.device, dtype=torch.bool),
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # Historical checkpoints cached only pairs with an edge's first face.
        # The saved faces determine both adjacency and orientation on restore.
        faces = state_dict["faces"].to(self.faces.device)
        if self.native_cuda and faces.numel():
            low, high = torch.aminmax(faces)
            if low.item() < 0 or high.item() >= len(state_dict["vertices"]):
                raise ValueError("Saved SuGaR face index is outside the vertex array")
        neighbors, aligned = self._normal_pairs(faces)
        self.neighbors, self.aligned_edges = neighbors, aligned
        state_dict = {**state_dict, "neighbors": neighbors}
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @property
    def means(self):
        if self.native_cuda:
            return bound_centers(self.vertices, self.faces, self.weights)
        return (self.weights @ self.vertices[self.faces]).reshape(-1, 3)

    def frame(self):
        tri = self.vertices[self.faces]
        tangent = F.normalize(tri[:, 1] - tri[:, 0], dim=-1)
        normal = F.normalize(torch.linalg.cross(tangent, tri[:, 2] - tri[:, 0]), dim=-1)
        return tangent, normal

    def axes(self):
        t, n = [x.repeat_interleave(len(self.weights), 0) for x in self.frame()]
        if self.angle.ndim == 2:
            a, b = F.normalize(self.angle, dim=-1).unbind(-1)
            t = -t
        else:
            a, b = self.angle.cos(), self.angle.sin()
        t = a[:, None] * t + b[:, None] * torch.linalg.cross(n, t)
        return torch.stack((t, torch.linalg.cross(n, t), n), -1)

    @property
    def quats(self):
        return matrix_quaternions(self.axes())

    @property
    def scales(self):
        return torch.cat((self.log_radii.exp(), self.thickness), -1)

    @property
    def opacities(self):
        return self.opacity.sigmoid()

    @property
    def device(self):
        return self.vertices.device

    @property
    def count(self):
        return len(self.angle)

    @property
    def sh(self):
        if "sh" in self._parameters:
            return self._parameters["sh"]
        return torch.cat((self.sh_dc, self.sh_rest), dim=1)

    @property
    def params(self):
        return {"log_scales": self.scales.log(), "opacity_logits": self.opacity}

    def compensate(self, image, index):
        return image

    def parameter_groups(self, config):
        groups = [
            {"name": name, "params": [p], "lr": lr}
            for name, p, lr in (
                ("vertices", self.vertices, config.means_lr),
                ("tangent_scales", self.log_radii, config.scales_lr),
                ("tangent_rotation", self.angle, config.quats_lr),
                ("opacity", self.opacity, config.opacity_lr),
            )
        ]
        if "sh" in self._parameters:
            groups.append({"name": "sh", "params": [self.sh], "lr": config.features_lr})
        else:
            groups.extend([
                {"name": "sh_dc", "params": [self.sh_dc], "lr": config.features_lr},
                {"name": "sh_rest", "params": [self.sh_rest], "lr": config.features_lr / 20},
            ])
        return groups


class BoundPipeline(GaussianPipeline):
    def _render(self, renderer, camera, **kwargs):
        if self.config.render.backend == "bound-ewa":
            return renderer(self.model, camera, **kwargs)
        return super()._render(renderer, camera, **kwargs)

    def _split_checkpoint_sh(self, optimizer):
        # Older Studio checkpoints stored both SH bands in one Adam group. The
        # trainer restores that layout first, so split its moments at the same
        # time as its coefficients before taking the next step.
        model = self.model
        packed = model._parameters.pop("sh")
        group = next(g for g in optimizer.param_groups if g["name"] == "sh")
        optimizer.param_groups.remove(group)
        moments = optimizer.state.pop(packed, {})
        for name, band, divisor in (("sh_dc", slice(0, 1), 1), ("sh_rest", slice(1, None), 20)):
            parameter = nn.Parameter(packed.detach()[:, band].contiguous())
            setattr(model, name, parameter)
            optimizer.add_param_group({**group, "name": name, "params": [parameter],
                                       "lr": group["lr"] / divisor})
            if moments:
                optimizer.state[parameter] = {
                    key: value[:, band].contiguous() if key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")
                    else value.clone() if isinstance(value, torch.Tensor) else value
                    for key, value in moments.items()
                }

    def update_learning_rates(self, step, optimizer):
        if "sh" in self.model._parameters:
            self._split_checkpoint_sh(optimizer)
        # Refinement starts at iteration one, independently of the input checkpoint.
        super().update_learning_rates(step if self.config.data.sugar_dtu else step + 1, optimizer)
        t = min((step + 1) / 30000, 1)
        config = self.config.train
        position_lr = math.exp((1 - t) * math.log(config.means_lr) + t * math.log(config.means_lr_final))
        for group in optimizer.param_groups:
            if group["name"] == "vertices":
                group["lr"] = position_lr * self.vertex_lr_scale

    def make_model(self, points, colors):
        centers = torch.stack(
            [self.data.frames[i].camera.origin for i in self.data.train_indices]
        )
        extent = 1.1 * (centers - centers.mean(0)).norm(dim=-1).max()
        self.data.initialization_report.update(policy=(
            "Colored mesh and checkpoint cameras" if self.config.data.sugar_dtu
            else "Gaussian checkpoint with mesh-bound barycentric centers"
        ))
        model = BoundGaussians(
            self.config, points, colors, thickness=max(float(extent) * 1e-6, 1e-12)
        )
        # The DTU invocation uses the requested foreground vertex budget
        # in the position schedule even if decimation produced fewer vertices.
        target = 1_000_000 if self.config.data.sugar_dtu else len(model.vertices)
        self.vertex_lr_scale = 10 * float(extent) / math.sqrt(target)
        return model

    def after_backward(self, output):
        pass  # Fixed face-to-Gaussian correspondence.

    def after_step(self, step, optimizer):
        pass

    def state_dict(self):
        return {"model": self.model.state_dict()}

    def load_state_dict(self, state):
        saved = state["model"]
        if "sh" in saved and "sh" not in self.model._parameters:
            del self.model.sh_dc, self.model.sh_rest
            self.model._parameters["sh"] = nn.Parameter(torch.empty_like(saved["sh"], device=self.model.device))
        self.model.load_state_dict(saved)

    def save_representation(self, output):
        _check_faces(self.model.vertices.detach()[self.model.faces])
        path = Path(output) / "gaussians.ply"
        write_gaussians(path, self.model)
        from ...mesh.io import write_mesh

        surface = Path(output) / "bound_surface.ply"
        write_mesh(
            surface,
            self.model.vertices.detach().cpu().numpy(),
            self.model.faces.cpu().numpy(),
        )
        return {
            "kind": "mesh-bound-gaussians",
            "path": str(path),
            "surface": str(surface),
            "count": self.model.count,
        }
