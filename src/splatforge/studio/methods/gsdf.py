"""Studio recipe for GSDF joint Gaussian and neural SDF optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from ..._paths import output_path
from ..artifacts import RunLock
from ..config import StudioConfig, load_config
from .native import ColmapConfig


@dataclass
class GSDFDataConfig(ColmapConfig):
    profile: str = ""
    python: str = ""


@dataclass
class GSDFRenderConfig:
    backend: str = "gsdf-cuda"
    normal_loss: str = "studio"


@dataclass
class GSDFTrainConfig:
    output: str = "outputs/run"
    device: str = "cuda"
    steps: int = 30_000
    gaussian_warmup: int = 15_000


@dataclass
class GSDFExportConfig:
    kind: str = "method"
    mesh_resolution: int | None = None


@dataclass
class GSDFConfig:
    method: str = "gsdf"
    data: GSDFDataConfig = field(default_factory=GSDFDataConfig)
    render: GSDFRenderConfig = field(default_factory=GSDFRenderConfig)
    train: GSDFTrainConfig = field(default_factory=GSDFTrainConfig)
    export: GSDFExportConfig = field(default_factory=GSDFExportConfig)

    to_dict = StudioConfig.to_dict
    save = StudioConfig.save

    def validate(self):
        for key in ("source", "source_root", "profile"):
            if not isinstance(getattr(self.data, key), str) or not getattr(self.data, key):
                raise ValueError(f"GSDF requires data.{key}")
        if not isinstance(self.data.python, str):
            raise ValueError("data.python must be a Python interpreter path")
        if type(self.data.downscale) is not int or self.data.downscale < 1:
            raise ValueError("data.downscale must be a positive integer")
        if self.render.backend != "gsdf-cuda" or self.render.normal_loss not in ("studio", "upstream"):
            raise ValueError("GSDF requires gsdf-cuda and studio or upstream normal loss")
        if not isinstance(self.train.device, str) or not re.fullmatch(r"cuda(?::[0-9]+)?", self.train.device):
            raise ValueError("GSDF requires train.device=cuda or cuda:N")
        if type(self.train.steps) is not int or self.train.steps < 2:
            raise ValueError("GSDF needs at least two joint training iterations")
        if type(self.train.gaussian_warmup) is not int or self.train.gaussian_warmup < 1:
            raise ValueError("train.gaussian_warmup must be a positive iteration count")
        if self.export.kind not in ("method", "mesh", "gaussians"):
            raise ValueError("GSDF exports a neural SDF mesh or a Scaffold-GS model")
        resolution = self.export.mesh_resolution
        if resolution is not None and (type(resolution) is not int or resolution < 2):
            raise ValueError("export.mesh_resolution must be at least 2")
        return self


class GSDF:
    name = "gsdf"
    description = "Scaffold-GS and neural signed distance field with mutual supervision"
    exporter = "sdf-marching-cubes"
    requires_prior = False

    @staticmethod
    def default_config():
        return GSDFConfig()

    @classmethod
    def train_run(cls, config, resume=None):
        root = output_path(config.train.output)
        for key in ("source", "source_root", "profile", "python"):
            value = getattr(config.data, key)
            if value:
                setattr(config.data, key, str(Path(value).expanduser().resolve(strict=True)))
        source, upstream = Path(config.data.source), Path(config.data.source_root)
        if not (source / "images").is_dir() or any(
            not (source / "sparse" / "0" / file).is_file() for file in ("cameras.bin", "images.bin", "points3D.bin")
        ):
            raise ValueError("GSDF needs images and a binary COLMAP model in sparse/0/")
        if not (upstream / "instant_nsr" / "systems" / "neus.py").is_file():
            raise ValueError("data.source_root must be the official GSDF checkout")
        config.train.output = str(root)
        settings, training = root / "config.yaml", root / "training"
        model, weights, sdf = _products(config, training)
        with RunLock(root):
            if resume:
                previous = load_config(settings)
                if resume == "latest" and previous.method == cls.name and previous.data == config.data and (
                    previous.render == config.render and previous.train == config.train
                    and all(path.is_file() for path in (model, weights, sdf))
                ):
                    return sdf
                raise ValueError("GSDF can reopen completed runs. Use a new output for an interrupted run.")
            if any(path.name != "run.lock" for path in root.iterdir()):
                raise ValueError(f"{root} already has run files. Choose a new output directory.")
            temporary = settings.with_suffix(".yaml.tmp")
            config.save(temporary)
            temporary.replace(settings)
            _launch(config, training, "train")
            if any(not path.is_file() or path.stat().st_size == 0 for path in (model, weights, sdf)):
                raise RuntimeError("GSDF did not save both branches of the joint training run")
        return sdf

    @classmethod
    def export_run(cls, config, root, device=None):
        if device:
            config.train.device = device
            config.validate()
        training = output_path(root) / "training"
        model, weights, sdf = _products(config, training)
        with RunLock(training.parent):
            if config.export.kind == "gaussians":
                for path in (model, weights):
                    if not path.is_file():
                        raise FileNotFoundError(path)
                return {"exporter": "scaffold-gs", "path": str(model), "weights": str(weights)}
            if not sdf.is_file():
                raise FileNotFoundError(sdf)
            suffix = config.export.mesh_resolution or "profile"
            mesh = training / f"mesh-{suffix}.ply"
            if not mesh.is_file():
                _launch(config, training, "mesh", str(mesh))
            if not mesh.is_file() or mesh.stat().st_size == 0:
                raise RuntimeError("GSDF did not write its SDF isosurface")
            return {"exporter": cls.exporter, "path": str(mesh)}


def _products(config, training):
    iteration = config.train.gaussian_warmup + config.train.steps
    gaussian = training / "gs" / "point_cloud" / f"iteration_{iteration}"
    return gaussian / "point_cloud.ply", gaussian / "checkpoint.pth", training / "sdf.pt"


def _launch(config, training, action, mesh=""):
    interpreter = config.data.python or sys.executable
    runtime = Path(__file__).with_name("_gsdf_runtime.py")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=config.train.device.partition(":")[2] or "0")
    subprocess.run([
        interpreter, str(runtime), action, json.dumps(config.to_dict()), str(training), mesh,
    ], cwd=config.data.source_root, env=env, check=True, stdout=sys.stderr if action == "mesh" else None)
