"""Studio integration for building and applying a SoftGS source operator."""

from dataclasses import dataclass, field
from pathlib import Path
import re
import subprocess
import sys

from ..._paths import output_path
from ..artifacts import RunLock
from ..config import StudioConfig, load_config
from .native import NativeRenderConfig


@dataclass
class SoftGSDataConfig:
    source: str = ""
    source_controls: str = ""
    surface: str = ""
    cameras: str = ""
    measure: str = ""
    grid_cells: tuple[int, int, int] = (3, 3, 3)


@dataclass
class SoftGSTrainConfig:
    output: str = "outputs/softgs"
    device: str = "cpu"


@dataclass
class SoftGSRenderConfig(NativeRenderConfig):
    native_cuda: bool = False


@dataclass
class SoftGSExportConfig:
    kind: str = "operator"
    target_controls: str = ""
    output: str = ""
    color_transport: str = "studio"


@dataclass
class SoftGSConfig:
    method: str = "softgs"
    data: SoftGSDataConfig = field(default_factory=SoftGSDataConfig)
    render: SoftGSRenderConfig = field(default_factory=lambda: SoftGSRenderConfig("softgs-charts"))
    train: SoftGSTrainConfig = field(default_factory=SoftGSTrainConfig)
    export: SoftGSExportConfig = field(default_factory=SoftGSExportConfig)

    to_dict = StudioConfig.to_dict
    save = StudioConfig.save

    def validate(self):
        for key in ("source", "source_controls", "surface", "cameras", "measure"):
            if not isinstance(getattr(self.data, key), str):
                raise ValueError(f"data.{key} must be a path string")
        if not self.data.source or not self.data.source_controls:
            raise ValueError("SoftGS requires a Gaussian PLY and ordered source controls")
        if bool(self.data.surface) == bool(self.data.cameras):
            raise ValueError("Choose data.surface or data.cameras for the SoftGS source geometry")
        if len(self.data.grid_cells) != 3 or any(type(value) is not int or value < 1 for value in self.data.grid_cells):
            raise ValueError("data.grid_cells must contain three positive integers")
        if self.render.backend not in ("softgs-charts", "softgs"):
            raise ValueError("Unknown SoftGS operator backend")
        if self.render.backend == "softgs-charts" and self.export.color_transport != "studio":
            raise ValueError("softgs-charts uses Studio color transport")
        if not isinstance(self.train.device, str) or not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", self.train.device):
            raise ValueError("train.device must be cpu, cuda or cuda:N")
        if self.render.native_cuda and (
            self.render.backend != "softgs-charts" or self.train.device == "cpu"
        ):
            raise ValueError("SoftGS render.native_cuda requires softgs-charts and train.device=cuda")
        if self.export.kind not in ("method", "operator", "edit"):
            raise ValueError("SoftGS exports a source operator or an edited Gaussian PLY")
        if not isinstance(self.export.target_controls, str) or not isinstance(self.export.output, str):
            raise ValueError("SoftGS edit paths must be strings")
        if self.export.kind == "edit" and not self.export.target_controls:
            raise ValueError("SoftGS editing requires export.target_controls")
        if self.export.color_transport not in ("studio", "upstream"):
            raise ValueError("export.color_transport must be studio or upstream")
        return self


class SoftGS:
    name = "softgs"
    description = "SoftGS source operator and sparse-control Gaussian editing"
    exporter = "softgs-operator"
    requires_prior = False

    @classmethod
    def default_config(cls):
        return SoftGSConfig()

    @classmethod
    def train_run(cls, config, resume=None):
        if resume not in (None, "latest"):
            raise ValueError("SoftGS can reuse a source operator with --resume latest")
        root = output_path(config.train.output)
        config.train.output = str(root)
        for key in ("source", "source_controls", "surface", "cameras", "measure"):
            value = getattr(config.data, key)
            if value:
                setattr(config.data, key, str(Path(value).expanduser().resolve(strict=True)))
        operator = root / "operator.npz"
        settings = root / "config.yaml"
        with RunLock(root):
            if resume:
                previous = load_config(settings)
                if previous.method != cls.name or previous.data != config.data or previous.render != config.render or previous.train.device != config.train.device:
                    raise ValueError("Reusing a SoftGS run requires the original model, controls, and build settings")
                if operator.is_file():
                    if config.render.backend == "softgs-charts":
                        from .soft_deform import validate_operator
                        validate_operator(operator)
                    return operator
            elif any(path.name != "run.lock" for path in root.iterdir()):
                raise ValueError(f"{root} already has run files. Use --resume latest or a new output directory.")
            temporary = settings.with_suffix(".yaml.tmp")
            config.save(temporary)
            temporary.replace(settings)
            if config.render.backend == "softgs-charts":
                from .soft_deform import build
                build(config, operator)
                return operator
            args = ["build", "--model", config.data.source, "--source", config.data.source_controls,
                    "--output", str(operator), "--gram-device", config.train.device]
            if config.data.surface:
                args.extend(["--surface", config.data.surface])
            else:
                args.extend(["--cameras", config.data.cameras])
            if config.data.measure:
                args.extend(["--measure", config.data.measure])
            else:
                args.extend(["--grid-cells", *map(str, config.data.grid_cells)])
            subprocess.run([sys.executable, "-m", "softgs.cli", *args], check=True)
            if not operator.is_file():
                raise RuntimeError("SoftGS did not write the source operator")
        return operator

    @classmethod
    def export_run(cls, config, root, device=None):
        root = output_path(root)
        operator = root / "operator.npz"
        with RunLock(root):
            if not operator.is_file():
                raise FileNotFoundError(operator)
            if config.export.kind != "edit":
                if config.render.backend == "softgs-charts":
                    from .soft_deform import validate_operator
                    validate_operator(operator)
                return {"exporter": cls.exporter, "path": str(operator)}
            if device is not None and not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", str(device)):
                raise ValueError("SoftGS edit device must be cpu, cuda or cuda:N")
            target = Path(config.export.target_controls).expanduser().resolve(strict=True)
            edited = output_path(config.export.output or root / "edited.ply")
            if edited.suffix.lower() != ".ply" or edited.exists():
                raise ValueError("SoftGS edit needs a new .ply output path")
            if config.render.backend == "softgs-charts":
                from .soft_deform import edit
                edit(config.data.source, operator, target, edited, device=device or "cpu")
                return {"exporter": "softgs-edit", "path": str(edited)}
            if device not in (None, "cpu"):
                raise ValueError("CUDA edit requires the Studio softgs-charts backend")
            command = [sys.executable, "-m", "softgs.cli"]
            if config.export.color_transport == "studio":
                command = [sys.executable, "-c", "from splatforge.studio.methods.softgs import _edit; _edit()"]
            subprocess.run([*command, "edit", "--model", config.data.source,
                "--operator", str(operator), "--target", str(target), "--output", str(edited),
            ], check=True, stdout=sys.stderr)
            if not edited.is_file():
                raise RuntimeError("SoftGS did not write the edited Gaussian model")
            return {"exporter": "softgs-edit", "path": str(edited)}


def _color_rotation(jacobian, rotation, log_scale):
    """Proper polar rotation of the covariance-weighted deformation."""
    import torch

    derivative = torch.as_tensor(jacobian)
    basis = torch.as_tensor(rotation)
    scales = torch.as_tensor(log_scale)
    # A common variance factor cancels in the polar rotation.
    variance = (2.0 * (scales - scales.amax(dim=-1, keepdim=True))).exp()
    moment = ((derivative @ basis) * variance.unsqueeze(-2)) @ basis.transpose(-1, -2)
    left, _, right = torch.linalg.svd(moment)
    proper = torch.linalg.det(left @ right) > 0
    last_sign = torch.where(proper, 1.0, -1.0).to(dtype=left.dtype)
    oriented = torch.cat((left[..., :2], left[..., 2:] * last_sign[:, None, None]), dim=-1)
    return (oriented @ right).numpy()


def _edit():
    from importlib import import_module

    from softgs.cli import main

    import_module("softgs.transport").covariance_polar = _color_rotation
    main()
