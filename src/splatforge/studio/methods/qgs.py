"""QGS training and surface export through the author's quadratic renderer."""

from __future__ import annotations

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
class QGSDataConfig(ColmapConfig):
    profile: str = ""


@dataclass
class QGSRenderConfig:
    backend: str = "qgs-cuda"
    normals: str = "studio"


@dataclass
class QGSTrainConfig:
    output: str = "outputs/run"
    device: str = "cuda"
    steps: int = 30_000


@dataclass
class QGSExportConfig:
    kind: str = "method"


@dataclass
class QGSConfig:
    method: str = "qgs"
    data: QGSDataConfig = field(default_factory=QGSDataConfig)
    render: QGSRenderConfig = field(default_factory=QGSRenderConfig)
    train: QGSTrainConfig = field(default_factory=QGSTrainConfig)
    export: QGSExportConfig = field(default_factory=QGSExportConfig)

    to_dict = StudioConfig.to_dict
    save = StudioConfig.save

    def validate(self):
        if not isinstance(self.data.source, str) or not self.data.source:
            raise ValueError("QGS requires a COLMAP scene in data.source")
        if not isinstance(self.data.source_root, str) or not self.data.source_root:
            raise ValueError("QGS requires the official checkout in data.source_root")
        if type(self.data.downscale) is not int or self.data.downscale < 1:
            raise ValueError("data.downscale must be a positive integer")
        if not isinstance(self.data.profile, str):
            raise ValueError("data.profile must be a QGS YAML file path")
        if self.render.backend != "qgs-cuda" or self.render.normals not in ("studio", "upstream"):
            raise ValueError("QGS requires qgs-cuda and studio or upstream normals")
        if not isinstance(self.train.device, str) or not re.fullmatch(r"cuda(?::[0-9]+)?", self.train.device):
            raise ValueError("QGS requires train.device=cuda or cuda:N")
        if type(self.train.steps) is not int or self.train.steps < 2:
            raise ValueError("QGS needs at least two iterations, including the final save iteration")
        if self.export.kind not in ("method", "mesh", "gaussians"):
            raise ValueError("QGS exports a TSDF mesh or a quadratic Gaussian PLY")
        return self


class QGS:
    name = "qgs"
    description = "Quadratic Gaussian primitives with second-order surface geometry"
    requires_prior = False
    exporter = "tsdf"

    @staticmethod
    def default_config():
        return QGSConfig()

    @classmethod
    def train_run(cls, config, resume=None):
        root = output_path(config.train.output)
        source = Path(config.data.source).expanduser().resolve(strict=True)
        upstream = Path(config.data.source_root).expanduser().resolve(strict=True)
        if not (source / "images").is_dir() or not (source / "sparse" / "0").is_dir():
            raise ValueError("QGS needs images/ and sparse/0/ in the COLMAP scene")
        for required in ("train.py", "render.py", "config/base.yaml"):
            if not (upstream / required).is_file():
                raise FileNotFoundError(upstream / required)
        config.data.source, config.data.source_root = str(source), str(upstream)
        if config.data.profile:
            config.data.profile = str(Path(config.data.profile).expanduser().resolve(strict=True))
        config.train.output = str(root)
        settings = root / "config.yaml"
        training = root / "training"
        model = _model_path(training, config.train.steps)
        with RunLock(root):
            if resume:
                previous = load_config(settings)
                if resume == "latest" and previous.method == cls.name and previous.data == config.data and (
                    previous.render == config.render and previous.train.steps == config.train.steps
                    and model.is_file()
                ):
                    return model
                raise ValueError("QGS can reopen a completed run. Interrupted runs need a new output directory.")
            if any(path.name != "run.lock" for path in root.iterdir()):
                raise ValueError(f"{root} already has run files. Choose a new output directory.")
            temporary = settings.with_suffix(".yaml.tmp")
            config.save(temporary)
            temporary.replace(settings)
            _launch(config, training, "train")
            if not model.is_file() or model.stat().st_size == 0:
                raise RuntimeError("QGS did not write its final quadratic Gaussian PLY")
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
                return {"exporter": "qgs-gaussians", "path": str(model)}
            _launch(config, training, "mesh")
            mesh_dir = training / "train" / f"ours_{config.train.steps}"
            meshes = [path for path in mesh_dir.glob("fuse*_post.ply") if path.stat().st_size > 0]
            if len(meshes) != 1:
                raise RuntimeError("QGS did not write a single post-processed TSDF mesh")
            return {"exporter": cls.exporter, "path": str(meshes[0])}


def _model_path(training, step):
    return training / "point_cloud" / f"iteration_{step}" / "point_cloud.ply"


def _launch(config, training, action):
    subprocess.run([
        sys.executable, "-c", "from splatforge.studio.methods.qgs import _run; _run()",
        action, json.dumps(config.to_dict()), str(training),
    ], cwd=config.data.source_root, check=True, stdout=sys.stderr if action == "mesh" else None)


def _surface_normals(view, depth):
    """Camera-space points and signed normals at QGS half-pixel centers."""
    import torch
    from ..losses import surface_depth_geometry

    fx, fy, cx, cy = torch.as_tensor(view.cam_intr, device=depth.device, dtype=depth.dtype)
    zero, one = depth.new_zeros(()), depth.new_ones(())
    intrinsics = torch.stack((fx, zero, cx, zero, fy, cy, zero, zero, one)).reshape(3, 3)
    return surface_depth_geometry(depth[0], intrinsics)


def _upstream_config(config, training):
    from omegaconf import OmegaConf

    upstream = Path(config.data.source_root)
    settings = OmegaConf.load(upstream / "config" / "base.yaml")
    if config.data.profile:
        settings = OmegaConf.merge(settings, OmegaConf.load(config.data.profile))
    settings.root_dir = config.data.source
    settings.model_path = settings.load_model_path = settings.gs_model.output_dir = str(training)
    settings.dataset.downsample = 1 / config.data.downscale
    settings.dataset.data_device = config.train.device
    settings.optimizer.iterations = config.train.steps
    settings.skip_train = settings.skip_test = settings.skip_metrics = settings.skip_cull = True
    settings.skip_mesh = settings.render_path = False
    return settings


def _run():
    import torch

    action, payload, destination = sys.argv[1:]
    config = update_dataclass(QGSConfig(), json.loads(payload)).validate()
    if not torch.cuda.is_available():
        raise RuntimeError("QGS needs CUDA-enabled PyTorch and a visible CUDA device")
    source = Path(config.data.source_root)
    sys.path.insert(0, str(source))
    from utils.general_utils import safe_state

    safe_state(False)
    torch.cuda.set_device("cuda:0" if config.train.device == "cuda" else config.train.device)
    if config.render.normals == "studio":
        import gaussian_renderer

        gaussian_renderer.depth_to_normal = _surface_normals
    if action == "train":
        # The release script's main block runs benchmark helpers. Invoke its trainer directly.
        trainer = runpy.run_path(str(source / "train.py"))["training"]
        trainer(_upstream_config(config, Path(destination)), [], [config.train.steps], [], None, -1)
        return
    sys.argv = [str(source / "render.py"), "--conf_path", str(Path(destination) / "config.yaml"),
                "--iteration", str(config.train.steps)]
    runpy.run_path(sys.argv[0], run_name="__main__")
