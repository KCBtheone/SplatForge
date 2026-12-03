"""Studio recipes for the distinct SOF and GGGS CUDA renderers."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import runpy
import subprocess
import sys

from ..._paths import output_path
from ..artifacts import RunLock
from ..config import StudioConfig, load_config, update_dataclass
from .native import ColmapConfig


@dataclass
class StochasticRenderConfig:
    backend: str
    geometry: str = "studio"


@dataclass
class StochasticTrainConfig:
    output: str = "outputs/run"
    device: str = "cuda"
    steps: int = 30_000
    regularization_from: int | None = None


@dataclass
class StochasticExportConfig:
    kind: str = "method"


@dataclass
class StochasticConfig:
    method: str
    render: StochasticRenderConfig
    data: ColmapConfig = field(default_factory=ColmapConfig)
    train: StochasticTrainConfig = field(default_factory=StochasticTrainConfig)
    export: StochasticExportConfig = field(default_factory=StochasticExportConfig)

    to_dict = StudioConfig.to_dict
    save = StudioConfig.save

    def validate(self):
        if not isinstance(self.data.source, str) or not self.data.source:
            raise ValueError(f"{self.method} requires a COLMAP scene in data.source")
        if not isinstance(self.data.source_root, str) or not self.data.source_root:
            raise ValueError(f"{self.method} requires its author checkout in data.source_root")
        if type(self.data.downscale) is not int or self.data.downscale not in (1, 2, 4, 8):
            raise ValueError("data.downscale must be 1, 2, 4 or 8")
        if self.render.backend != f"{self.method}-cuda" or self.render.geometry not in ("studio", "upstream"):
            raise ValueError(f"{self.method} requires {self.method}-cuda and studio or upstream geometry")
        if not isinstance(self.train.device, str) or not re.fullmatch(r"cuda(?::[0-9]+)?", self.train.device):
            raise ValueError(f"{self.method} requires train.device=cuda or cuda:N")
        if type(self.train.steps) is not int or self.train.steps < 2:
            raise ValueError("Use at least two iterations, including the final save iteration")
        start = self.train.regularization_from
        if start is not None and (type(start) is not int or start < 0):
            raise ValueError("train.regularization_from must be a nonnegative iteration number")
        if self.export.kind not in ("method", "mesh", "gaussians"):
            raise ValueError(f"{self.method} exports a tetrahedral mesh or a Gaussian PLY")
        return self


class _StochasticMethod:
    requires_prior = False
    exporter = "tetrahedra"

    @classmethod
    def default_config(cls):
        return StochasticConfig(cls.name, StochasticRenderConfig(f"{cls.name}-cuda"))

    @classmethod
    def train_run(cls, config, resume=None):
        root = output_path(config.train.output)
        source = Path(config.data.source).expanduser().resolve(strict=True)
        upstream = Path(config.data.source_root).expanduser().resolve(strict=True)
        if not (source / "images").is_dir() or not (source / "sparse" / "0").is_dir():
            raise ValueError(f"{cls.name} needs images/ and sparse/0/ in the COLMAP scene")
        for required in ("train.py", cls.mesh_script):
            if not (upstream / required).is_file():
                raise FileNotFoundError(upstream / required)
        config.data.source, config.data.source_root = str(source), str(upstream)
        config.train.output = str(root)
        settings = root / "config.yaml"
        training = root / "training"
        model = _model_path(training, config.train.steps)
        with RunLock(root):
            if resume:
                previous = load_config(settings)
                if resume == "latest" and previous.method == cls.name and previous.data == config.data and (
                    previous.render == config.render and previous.train == config.train and model.is_file()
                ):
                    return model
                raise ValueError(f"{cls.name} can reopen completed runs. Use a new output for an interrupted run.")
            if any(path.name != "run.lock" for path in root.iterdir()):
                raise ValueError(f"{root} already has run files. Choose a new output directory.")
            temporary = settings.with_suffix(".yaml.tmp")
            config.save(temporary)
            temporary.replace(settings)
            _launch(config, training, "train")
            if not model.is_file() or model.stat().st_size == 0:
                raise RuntimeError(f"{cls.name} did not write its final Gaussian PLY")
        return model

    @classmethod
    def export_run(cls, config, root, device=None):
        if device:
            config.train.device = device
            config.validate()
        training = output_path(root) / "training"
        model = _model_path(training, config.train.steps)
        with RunLock(training.parent):
            if not model.is_file():
                raise FileNotFoundError(model)
            if config.export.kind == "gaussians":
                return {"exporter": "gaussians", "path": str(model)}
            mesh = training / cls.mesh_output.format(step=config.train.steps)
            if not mesh.is_file():
                _launch(config, training, "mesh")
            if not mesh.is_file() or mesh.stat().st_size == 0:
                raise RuntimeError(f"{cls.name} did not write its tetrahedral mesh")
            return {"exporter": cls.exporter, "path": str(mesh)}


class SOF(_StochasticMethod):
    name = "sof"
    description = "Stochastic solid opacity fields with depth-sorted Gaussian integration"
    mesh_script = "extract_mesh_tets.py"
    mesh_output = "test/ours_{step}/mesh_faster_binary_search_7.ply"


class GGGS(_StochasticMethod):
    name = "gggs"
    description = "Grounding Gaussian Splatting Geometry with Stochastic Solids"
    mesh_script = "mesh_extract_tetrahedra.py"
    mesh_output = "recon_post.ply"


def _model_path(training, step):
    return training / "point_cloud" / f"iteration_{step}" / "point_cloud.ply"


def _launch(config, training, action):
    subprocess.run([
        sys.executable, "-c", "from splatforge.studio.methods.stochastic import _run; _run()",
        config.method, action, json.dumps(config.to_dict()), str(training),
    ], cwd=config.data.source_root, check=True, stdout=sys.stderr if action == "mesh" else None)


def _edge_magnitude(image):
    """Sum of the channel-wise central-difference norms used by SOF."""
    import torch
    import torch.nn.functional as F

    if min(image.shape[:2]) < 3:
        return image[..., 0] * 0
    vertical = image[2:, 1:-1] - image[:-2, 1:-1]
    horizontal = image[1:-1, 2:] - image[1:-1, :-2]
    magnitude = torch.linalg.vector_norm(vertical, dim=-1) + torch.linalg.vector_norm(horizontal, dim=-1)
    return F.pad(magnitude, (1, 1, 1, 1))


def _gggs_normals(view, depth):
    """GGGS integer-center depth normals and five-pixel validity mask."""
    import torch
    import torch.nn.functional as F

    height, width = depth.shape[-2:]
    if hasattr(view, "K"):
        cx, cy = (width - 1) / 2, (height - 1) / 2
        fx, fy = view.K.diag()[:2]
    else:
        cx, cy, fx, fy = view.Cx, view.Cy, view.Fx, view.Fy
    x = (torch.arange(width, device=depth.device, dtype=depth.dtype) - cx) / fx
    y = (torch.arange(height, device=depth.device, dtype=depth.dtype) - cy) / fy
    points = depth[0, ..., None] * torch.stack(torch.broadcast_tensors(x[None], y[:, None], x.new_ones(())), -1)
    if min(height, width) < 3:
        return points.movedim(-1, 0) * 0, torch.zeros_like(depth, dtype=torch.bool)
    vertical = points[2:, 1:-1] - points[:-2, 1:-1]
    horizontal = points[1:-1, 2:] - points[1:-1, :-2]
    normal = F.normalize(torch.linalg.cross(vertical, horizontal), dim=-1).movedim(-1, 0)
    valid = depth > 0
    center = valid[:, 1:-1, 1:-1] & valid[:, 2:, 1:-1] & valid[:, :-2, 1:-1]
    center &= valid[:, 1:-1, 2:] & valid[:, 1:-1, :-2]
    return F.pad(normal, (1, 1, 1, 1)), F.pad(center, (1, 1, 1, 1))


def _run():
    import torch

    name, action, payload, destination = sys.argv[1:]
    recipe = {"sof": SOF, "gggs": GGGS}[name]
    config = update_dataclass(recipe.default_config(), json.loads(payload)).validate()
    if not torch.cuda.is_available():
        raise RuntimeError(f"{name} needs CUDA-enabled PyTorch and a visible CUDA device")
    source = Path(config.data.source_root)
    sys.path.insert(0, str(source))
    from arguments import ModelParams, OptimizationParams, PipelineParams
    from gaussian_renderer import network_gui
    from utils.general_utils import safe_state

    safe_state(False)
    torch.cuda.set_device("cuda:0" if config.train.device == "cuda" else config.train.device)
    network_gui.try_connect = lambda: None

    parser = ArgumentParser()
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    optimization = OptimizationParams(parser)
    arguments = ["-s", config.data.source, "-m", destination, "-r", str(config.data.downscale),
                 "--data_device", config.train.device, "--iterations", str(config.train.steps)]
    if recipe is SOF:
        from arguments import MeshingParams, SplattingSettings

        meshing = MeshingParams(parser)
        splatting = SplattingSettings(parser)
    else:
        arguments.extend(["--use_decoupled_appearance", "3"])

    args = parser.parse_args(arguments)
    dataset, options, pipe = model.extract(args), optimization.extract(args), pipeline.extract(args)
    if action == "mesh":
        extract = runpy.run_path(str(source / recipe.mesh_script))["extract_mesh"]
        if recipe is SOF:
            from gaussian_renderer import ExtendedSettings

            settings = ExtendedSettings.from_json(str(Path(destination) / "config.json"))
            mesh_settings = extract.__globals__["MeshingSettings"](
                0.02, 1e6, False, False, extract.__globals__["BoundingSetting"].SIGMA_333,
                "mesh_faster_binary_search",
            )
            extract(dataset, config.train.steps, pipe, mesh_settings, splat_args=settings)
        else:
            extract(dataset, config.train.steps, pipe, False, False, False, 1)
        return

    trainer = runpy.run_path(str(source / "train.py"))["training"]
    final = [config.train.steps]
    if recipe is SOF:
        if config.render.geometry == "studio":
            trainer.__globals__["central_diff"] = _edge_magnitude
        mesh_settings = meshing.extract(args)
        if config.train.regularization_from is not None:
            mesh_settings.depth_normal_from_iter = mesh_settings.distortion_from_iter = config.train.regularization_from
        trainer(dataset, options, pipe, mesh_settings, [], final, [], None, -1, splatting.get_settings(args))
    else:
        if config.render.geometry == "studio":
            trainer.__globals__["depth_to_normal"] = _gggs_normals
        if config.train.regularization_from is not None:
            options.regularization_from_iter = config.train.regularization_from
        trainer(dataset, options, pipe, [], final, [], None, -1)
