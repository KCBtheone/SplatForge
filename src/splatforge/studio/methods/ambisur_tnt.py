"""Studio recipe for independent AmbiSuR TNT training and export."""

from dataclasses import dataclass, field
from pathlib import Path
import re

from ..._paths import output_path
from ..ambisur_tnt.recipe import SCENE_SETTINGS, scene_recipe
from ..artifacts import RunLock
from ..config import StudioConfig, load_config
from .native import NativeRenderConfig


@dataclass
class TNTDataConfig:
    source: str = ""
    scene: str = ""
    images: str = "images"
    downscale: int = 2
    priors: str = ""
    initial_ply: str = ""


@dataclass
class TNTTrainConfig:
    output: str = "outputs/ambisur-tnt"
    device: str = "cuda"
    steps: int = 30_000
    seed: int = 0
    checkpoint_every: int = 5_000
    export_on_finish: bool = True


@dataclass
class TNTExportConfig:
    kind: str = "method"


@dataclass
class TNTConfig:
    method: str = "ambisur-tnt"
    data: TNTDataConfig = field(default_factory=TNTDataConfig)
    render: NativeRenderConfig = field(default_factory=lambda: NativeRenderConfig("triton"))
    train: TNTTrainConfig = field(default_factory=TNTTrainConfig)
    export: TNTExportConfig = field(default_factory=TNTExportConfig)
    recipe: dict = field(default_factory=dict)

    to_dict = StudioConfig.to_dict
    save = StudioConfig.save

    def scene_name(self):
        requested = (self.data.scene or Path(self.data.source).name).casefold()
        for scene in SCENE_SETTINGS:
            if scene.casefold() == requested:
                return scene
        if self.data.scene:
            raise ValueError(f"data.scene must be one of {', '.join(SCENE_SETTINGS)}")
        return "default"

    def effective_recipe(self):
        return scene_recipe(self.scene_name(), {
            **self.recipe, "iterations": self.train.steps,
            "resolution": self.data.downscale, "seed": self.train.seed,
        })

    def validate(self):
        if not isinstance(self.data.source, str) or not self.data.source:
            raise ValueError("data.source must point to a COLMAP scene")
        for name in ("scene", "images", "priors", "initial_ply"):
            if not isinstance(getattr(self.data, name), str):
                raise ValueError(f"data.{name} must be a string")
        if type(self.train.checkpoint_every) is not int or self.train.checkpoint_every < 0:
            raise ValueError("train.checkpoint_every must be a nonnegative integer")
        if type(self.train.seed) is not int or not 0 <= self.train.seed < 2**32:
            raise ValueError("train.seed must be a uint32")
        if type(self.train.export_on_finish) is not bool:
            raise ValueError("train.export_on_finish must be a boolean")
        if self.render.backend not in ("triton", "torch"):
            raise ValueError("render.backend must be triton or torch")
        if not isinstance(self.train.device, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", self.train.device):
            raise ValueError("train.device must be cpu, cuda or cuda:N")
        if self.render.backend == "triton" and self.train.device == "cpu":
            raise ValueError("Triton requires CUDA. Use --backend torch for CPU training.")
        if self.export.kind not in ("method", "mesh", "tsdf", "gaussians"):
            raise ValueError("ambisur-tnt exports a TSDF mesh or Gaussians")
        if not isinstance(self.recipe, dict):
            raise ValueError("recipe must be a mapping")
        if self.recipe.keys() & {"iterations", "resolution", "seed"}:
            raise ValueError("Set train.steps, data.downscale and train.seed in their Studio sections")
        self.effective_recipe()
        return self


def _latest_checkpoint(training):
    checkpoints = [
        path for path in training.glob("checkpoint_*.pt")
        if path.is_file() and path.stem.removeprefix("checkpoint_").isdigit()
    ]
    return max(checkpoints, key=lambda path: int(path.stem.removeprefix("checkpoint_")), default=None)


class AmbiSuRTNT:
    name = "ambisur-tnt"
    description = "AmbiSuR TNT scene presets with independent training and Triton rasterization"
    exporter = "tsdf-open3d"
    requires_prior = True

    @classmethod
    def default_config(cls):
        return TNTConfig(method=cls.name)

    @classmethod
    def train_run(cls, config, resume=None):
        from ..ambisur_tnt.train import train

        root = output_path(config.train.output)
        config.train.output = str(root)
        config.data.scene = config.scene_name()
        for name in ("source", "priors", "initial_ply"):
            value = getattr(config.data, name)
            if value:
                setattr(config.data, name, str(Path(value).expanduser().resolve(strict=True)))
        recipe = config.effective_recipe()
        training = root / "training"
        settings = root / "config.yaml"
        model = training / "point_cloud.ply"
        with RunLock(root):
            if settings.exists():
                previous = load_config(settings)
                if previous.method != cls.name or previous.data != config.data:
                    raise ValueError(f"{root} belongs to a different method or dataset")
                if (
                    previous.effective_recipe() != recipe
                    or previous.render != config.render
                    or previous.train.device.split(":")[0] != config.train.device.split(":")[0]
                ):
                    raise ValueError("Resume requires the original training recipe, backend and device type")
            if (root / "checkpoints").exists() or (root / "checkpoint.pt").exists():
                raise ValueError(f"{root} already contains a different Studio checkpoint layout")

            completed = (training / "run.json").is_file() and model.is_file()
            if completed and resume != "latest":
                raise ValueError("Training is complete. Use sf-export or choose a new output directory.")
            if not completed:
                latest = _latest_checkpoint(training)
                if resume == "latest":
                    if latest is None:
                        raise FileNotFoundError(f"No AmbiSuR TNT checkpoint in {training}")
                    checkpoint = latest
                elif resume:
                    checkpoint = Path(resume).expanduser().resolve(strict=True)
                    if latest is not None and checkpoint != latest:
                        raise ValueError("This run already has a newer checkpoint. Use --resume latest or a new output.")
                else:
                    if training.exists():
                        raise ValueError("Training directory already exists. Use --resume latest or a new output.")
                    checkpoint = None
                device, backend = cls.execution(config)
                temporary = settings.with_suffix(".yaml.tmp")
                config.save(temporary)
                temporary.replace(settings)
                train(
                    Path(config.data.source), training, recipe, device,
                    initial_ply=Path(config.data.initial_ply) if config.data.initial_ply else None,
                    images=config.data.images,
                    priors=Path(config.data.priors) if config.data.priors else None,
                    resume=checkpoint, checkpoint_every=config.train.checkpoint_every,
                    raster_backend=backend,
                )
            if config.train.export_on_finish and not (root / "mesh.ply").is_file():
                cls._export(config, root)
        return model

    @classmethod
    def export_run(cls, config, root, device=None):
        root = output_path(root)
        if device:
            config.train.device = device
            config.validate()
        with RunLock(root):
            return cls._export(config, root)

    @classmethod
    def _export(cls, config, root):
        model = root / "training" / "point_cloud.ply"
        if not (model.parent / "run.json").is_file() or not model.is_file():
            raise FileNotFoundError(f"No completed AmbiSuR TNT training output in {model.parent}")
        if config.export.kind == "gaussians":
            return {"exporter": "gaussians", "path": str(model)}

        from ..ambisur_tnt.mesh import extract

        device, backend = cls.execution(config)
        mesh = root / "mesh.ply"
        extract(
            Path(config.data.source), model, mesh, config.effective_recipe(), device,
            images=config.data.images, raster_backend=backend,
        )
        return {"exporter": cls.exporter, "path": str(mesh)}

    @staticmethod
    def execution(config):
        import torch

        device = torch.device(config.train.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"{device} requires a CUDA-enabled PyTorch environment")
        if config.render.backend == "triton":
            try:
                from ..ambisur_tnt import raster_cuda  # noqa: F401
            except ImportError as exc:
                raise RuntimeError("Install Triton for the ambisur-tnt CUDA backend") from exc
            return device, "cuda"
        return device, "torch"
