"""SuGaR's mesh-bound refinement stage as a Studio recipe."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import subprocess
import sys

from ..._paths import output_path
from ..artifacts import RunLock
from ..config import StudioConfig, load_config


@dataclass
class SuGaRDataConfig:
    source: str = ""
    source_root: str = ""
    checkpoint: str = ""
    surface: str = ""
    python: str = ""
    initial_iteration: int = 7000
    gaussians_per_triangle: int = 1


@dataclass
class SuGaRRenderConfig:
    backend: str = "sugar-cuda"
    binding: str = "studio"


@dataclass
class SuGaRTrainConfig:
    output: str = "outputs/run"
    device: str = "cuda"
    steps: int = 15_000


@dataclass
class SuGaRExportConfig:
    kind: str = "method"


@dataclass
class SuGaRConfig:
    method: str = "sugar"
    data: SuGaRDataConfig = field(default_factory=SuGaRDataConfig)
    render: SuGaRRenderConfig = field(default_factory=SuGaRRenderConfig)
    train: SuGaRTrainConfig = field(default_factory=SuGaRTrainConfig)
    export: SuGaRExportConfig = field(default_factory=SuGaRExportConfig)

    to_dict = StudioConfig.to_dict
    save = StudioConfig.save

    def validate(self):
        for key in ("source", "source_root", "checkpoint", "surface"):
            if not isinstance(getattr(self.data, key), str) or not getattr(self.data, key):
                raise ValueError(f"SuGaR requires data.{key}")
        if not isinstance(self.data.python, str):
            raise ValueError("data.python must be a Python interpreter path")
        if type(self.data.initial_iteration) is not int or self.data.initial_iteration < 1:
            raise ValueError("data.initial_iteration must be a positive integer")
        if type(self.data.gaussians_per_triangle) is not int or self.data.gaussians_per_triangle not in (1, 3, 4, 6):
            raise ValueError("SuGaR supports 1, 3, 4 or 6 Gaussians per triangle")
        if self.render.backend != "sugar-cuda" or self.render.binding not in ("studio", "upstream"):
            raise ValueError("SuGaR requires sugar-cuda and studio or upstream mesh binding")
        if not isinstance(self.train.device, str) or not re.fullmatch(r"cuda(?::[0-9]+)?", self.train.device):
            raise ValueError("SuGaR requires train.device=cuda or cuda:N")
        if type(self.train.steps) is not int or self.train.steps < 1:
            raise ValueError("train.steps must be a positive integer")
        if self.export.kind not in ("method", "gaussians"):
            raise ValueError("SuGaR mesh-bound refinement exports a Gaussian PLY")
        return self


class SuGaR:
    name = "sugar"
    description = "SuGaR mesh-bound Gaussian refinement"
    exporter = "surface-gaussians"
    requires_prior = False

    @staticmethod
    def default_config():
        return SuGaRConfig()

    @classmethod
    def train_run(cls, config, resume=None):
        root = output_path(config.train.output)
        for key in ("source", "source_root", "checkpoint", "surface", "python"):
            value = getattr(config.data, key)
            if value:
                setattr(config.data, key, str(Path(value).expanduser().resolve(strict=True)))
        source, upstream = Path(config.data.source), Path(config.data.source_root)
        checkpoint = Path(config.data.checkpoint)
        initial_model = checkpoint / "point_cloud" / f"iteration_{config.data.initial_iteration}" / "point_cloud.ply"
        for required in (initial_model, checkpoint / "cameras.json", Path(config.data.surface),
                         upstream / "sugar_trainers" / "refine.py"):
            if not required.is_file():
                raise FileNotFoundError(required)
        if not (source / "images").is_dir():
            raise ValueError("SuGaR expects scene images under data.source/images")
        config.train.output = str(root)
        settings = root / "config.yaml"
        model = root / "gaussians.ply"
        with RunLock(root):
            if resume:
                previous = load_config(settings)
                if resume == "latest" and previous.method == cls.name and previous.data == config.data and (
                    previous.render == config.render and previous.train == config.train and model.is_file()
                ):
                    return model
                raise ValueError("SuGaR can reopen completed runs. Use a new output for an interrupted run.")
            if any(path.name != "run.lock" for path in root.iterdir()):
                raise ValueError(f"{root} already has run files. Choose a new output directory.")
            temporary = settings.with_suffix(".yaml.tmp")
            config.save(temporary)
            temporary.replace(settings)
            subprocess.run([
                config.data.python or sys.executable, str(Path(__file__).with_name("_sugar_runtime.py")),
                json.dumps(config.to_dict()), str(root),
            ], cwd=upstream, check=True)
            if not model.is_file() or model.stat().st_size == 0:
                raise RuntimeError("SuGaR did not write the refined Gaussian PLY")
        return model

    @classmethod
    def export_run(cls, config, root, device=None):
        root = output_path(root)
        model = root / "gaussians.ply"
        with RunLock(root):
            if not model.is_file():
                raise FileNotFoundError(model)
            return {"exporter": cls.exporter, "path": str(model)}
