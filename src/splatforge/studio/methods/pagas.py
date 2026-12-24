"""Studio recipe for pixel-aligned Gaussian depth refinement."""

from dataclasses import dataclass, field
from inspect import signature
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys

from ..._paths import output_path
from ..artifacts import RunLock
from ..config import StudioConfig, load_config


@dataclass
class PAGaSDataConfig:
    source: str = ""
    source_root: str = ""
    depth_folder: str = "depth_init"
    masks_folder: str = "masks"
    scale_factors: list[int] = field(default_factory=lambda: [2, 1])
    context_views: int = 10
    target_view: int | None = None
    pagas_dtu: bool = False


@dataclass
class PAGaSTrainConfig:
    output: str = "outputs/pagas"
    device: str = "cuda"
    steps: int = 100


@dataclass
class PAGaSRenderConfig:
    backend: str = "pixel-gaussians"
    projection: str = "studio"
    native_cuda: bool = False


@dataclass
class PAGaSExportConfig:
    kind: str = "depth"


@dataclass
class PAGaSConfig:
    method: str = "pagas"
    data: PAGaSDataConfig = field(default_factory=PAGaSDataConfig)
    render: PAGaSRenderConfig = field(default_factory=PAGaSRenderConfig)
    train: PAGaSTrainConfig = field(default_factory=PAGaSTrainConfig)
    export: PAGaSExportConfig = field(default_factory=PAGaSExportConfig)

    to_dict = StudioConfig.to_dict
    save = StudioConfig.save

    def validate(self):
        if not isinstance(self.data.source, str) or not self.data.source:
            raise ValueError("data.source must point to a COLMAP scene with initial depth maps")
        if self.render.backend == "pagas-gsplat" and not self.data.source_root:
            raise ValueError("data.source_root must point to the official PAGaS checkout")
        for name in ("depth_folder", "masks_folder"):
            value = getattr(self.data, name)
            if not isinstance(value, str) or not value or value in (".", "..") or Path(value).name != value:
                raise ValueError(f"data.{name} must name a folder inside the COLMAP scene")
        scales = self.data.scale_factors
        if (
            not isinstance(scales, list) or not scales
            or any(type(scale) is not int or scale not in (1, 2, 4, 8, 16) for scale in scales)
            or scales != sorted(set(scales), reverse=True)
        ):
            raise ValueError("data.scale_factors must list distinct factors from coarse to fine")
        if type(self.data.context_views) is not int or self.data.context_views < 1:
            raise ValueError("data.context_views must be positive")
        if self.data.pagas_dtu and scales != [2, 1]:
            raise ValueError("The PAGaS DTU recipe uses scales [2, 1]")
        target = self.data.target_view
        if target is not None and (type(target) is not int or target < 0):
            raise ValueError("data.target_view must be a nonnegative view index")
        if type(self.train.steps) is not int or self.train.steps < 1:
            raise ValueError("train.steps must be a positive step count per scale")
        devices = r"cpu|cuda(?::[0-9]+)?" if self.render.backend == "pixel-gaussians" else r"cuda(?::[0-9]+)?"
        if not re.fullmatch(devices, str(self.train.device)):
            raise ValueError("Unsupported PAGaS training device")
        if self.render.backend not in ("pixel-gaussians", "pagas-gsplat"):
            raise ValueError("Unknown PAGaS renderer")
        if self.render.native_cuda and (
            self.render.backend != "pixel-gaussians" or self.train.device.split(":")[0] != "cuda"
        ):
            raise ValueError("PAGaS render.native_cuda requires pixel-gaussians and train.device=cuda")
        if self.render.backend == "pixel-gaussians" and self.render.projection != "studio":
            raise ValueError("pixel-gaussians uses the Studio projection")
        if self.render.projection not in ("studio", "upstream"):
            raise ValueError("render.projection must be studio or upstream")
        if self.export.kind == "mesh":
            if (not self.data.pagas_dtu or self.render.backend != "pixel-gaussians"
                    or self.data.target_view is not None):
                raise ValueError("PAGaS mesh export requires an all-view native DTU run")
        elif self.export.kind not in ("depth", "method"):
            raise ValueError("PAGaS exports refined depth maps or a DTU mesh")
        return self


class PAGaS:
    name = "pagas"
    description = "Pixel-aligned 1DoF Gaussian depth refinement"
    exporter = "depth"
    requires_prior = True

    @classmethod
    def default_config(cls):
        return PAGaSConfig()

    @classmethod
    def train_run(cls, config, resume=None):
        if resume not in (None, "latest"):
            raise ValueError("PAGaS supports --resume latest at completed view boundaries")
        root = output_path(config.train.output)
        scene = Path(config.data.source).expanduser().resolve(strict=True)
        if config.render.backend == "pagas-gsplat":
            upstream = Path(config.data.source_root).expanduser().resolve(strict=True)
            if not (upstream / "train.py").is_file() or not (upstream / "pagas" / "splat_ops.py").is_file():
                raise ValueError(f"{upstream} is missing the official PAGaS training sources")
            config.data.source_root = str(upstream)
        if not (scene / "images").is_dir() or not any((scene / config.data.depth_folder).rglob("*.npz")):
            raise ValueError("PAGaS needs scene images and NPZ initial depths in the selected depth folder")
        config.data.source = str(scene)
        config.train.output = str(root)
        settings = root / "config.yaml"
        result = root / "refinement"
        with RunLock(root):
            if resume:
                previous = load_config(settings)
                if (
                    previous.method != cls.name or previous.data != config.data
                    or previous.render != config.render or previous.train.steps != config.train.steps
                ):
                    raise ValueError("Resume requires the original PAGaS dataset, scale and optimization settings")
                if (config.render.backend == "pagas-gsplat" and (result / "views.cfg").is_file()
                    and _first_pending_view(_output_views(config, _target_names(result)), result) is None):
                    return result / "depth"
            elif any(item.name != "run.lock" for item in root.iterdir()):
                raise ValueError(f"{root} already has run files. Use --resume latest or a new output directory.")
            temporary = settings.with_suffix(".yaml.tmp")
            config.save(temporary)
            temporary.replace(settings)
            if config.render.backend == "pixel-gaussians":
                from .pixel_refinement import refine
                refine(config, result)
                return result / "depth"
            subprocess.run(
                [sys.executable, "-c", "from splatforge.studio.methods.pagas import _train; _train()", str(settings)],
                cwd=upstream, env=_child_environment(config.train.device), check=True,
            )
        return result / "depth"

    @classmethod
    def export_run(cls, config, root, device=None):
        root = output_path(root)
        with RunLock(root):
            result = root / "refinement"
            targets = _target_names(result)
            views = _output_views(config, targets)
            if config.render.backend == "pixel-gaussians":
                from PIL import Image

                images = Path(config.data.source) / "images"
                for index in views:
                    shape = None
                    source_image = images / targets[index]
                    if source_image.is_file():
                        with Image.open(source_image) as image:
                            shape = (image.height, image.width)
                    if not _saved_view(result, index, shape):
                        raise ValueError(f"Invalid PAGaS depth for {targets[index]}. Use sf-train --resume latest.")
                if config.export.kind == "mesh":
                    from .pixel_refinement import fuse_dtu_depths

                    return fuse_dtu_depths(config.data, result, targets, root / "mesh.ply")
            elif _first_pending_view(views, result) is not None:
                raise ValueError("PAGaS refinement is incomplete. Use sf-train --resume latest.")
            return {"exporter": cls.exporter, "path": str(result / "depth"), "views": len(views)}


def _child_environment(device):
    environment = {**os.environ, "PYTHONUTF8": "1"}
    _, explicit, index = device.partition(":")
    if explicit:
        devices = environment.get("CUDA_VISIBLE_DEVICES")
        visible = devices.split(",") if devices is not None else None
        if visible is not None and (int(index) >= len(visible) or not visible[int(index)]):
            raise ValueError(f"{device} is outside CUDA_VISIBLE_DEVICES")
        environment["CUDA_VISIBLE_DEVICES"] = visible[int(index)] if visible is not None else index
    return environment


def _target_names(result):
    with (result / "views.cfg").open(encoding="utf-8") as views_file:
        lines = views_file.read().splitlines()
    if not lines or len(lines) % 2 or any(not line.strip() for line in lines):
        raise ValueError("Invalid saved PAGaS target/context list")
    return [line.strip() for line in lines[::2]]


def _output_views(config, targets):
    if config.data.target_view is not None:
        if config.data.target_view >= len(targets):
            raise ValueError("Selected PAGaS view is missing from the target/context list")
        return [config.data.target_view]
    return list(range(len(targets)))


def _saved_view(result, view, shape=None):
    from zipfile import BadZipFile

    import numpy as np

    path = result / "depth" / f"{view:06d}.npz"
    try:
        with np.load(path, allow_pickle=False) as saved:
            depth = saved["arr_0"]
            if "image_size" in saved and not np.array_equal(saved["image_size"],depth.shape):
                return False
    except (OSError, BadZipFile, ValueError, KeyError, EOFError):
        return False
    return (depth.dtype.kind in "fiu" and depth.ndim == 2 and (shape is None or depth.shape == shape)
            and np.isfinite(depth).all() and (depth >= 0).all() and (depth > 0).any())


def _first_pending_view(views, result):
    if not views:
        raise ValueError("PAGaS found no views to refine")
    pending = [view for view in views if not _saved_view(result, view)]
    if pending and pending != views[views.index(pending[0]):]:
        raise ValueError("The PAGaS run has a missing depth before a completed view. Choose a new output directory.")
    return pending[0] if pending else None


def _splat_centers(depth, mask, intrinsics):
    """Unproject valid pixel centers for a single reference view, in mask order."""
    import torch

    camera = intrinsics.reshape(3, 3)
    row, col = torch.where(mask.reshape(mask.shape[1:3]))
    pixels = torch.stack((col, row), dim=-1).to(depth.dtype) + 0.5
    z = depth[:, None]
    xy = z * (pixels - camera[:2, 2]) / camera.diagonal()[:2]
    return torch.cat((xy, z), dim=-1)


def _train():
    """Run the external trainer in an isolated Python process."""
    import torch

    config = load_config(Path(sys.argv[1]))
    if not torch.cuda.is_available():
        raise RuntimeError("PAGaS needs CUDA-enabled PyTorch and a visible CUDA device")
    from gsplat.rendering import rasterization

    if not {"depth_thres", "radius_thres"} <= signature(rasterization).parameters.keys():
        raise RuntimeError("Install gsplat with the official PAGaS opacity-aware rasterizer patch")

    source = Path(config.data.source_root)
    sys.path.insert(0, str(source))
    upstream = runpy.run_path(str(source / "train.py"))
    if config.render.projection == "studio":
        from pagas import splat_ops

        # The upstream rasterizer obtains Gaussian means through this entry point.
        splat_ops.depth1D_to_3D = _splat_centers
    result = Path(config.train.output) / "refinement"
    options = upstream["Config"](
        data_dir=config.data.source, result_dir=str(result), depth_init_type=config.data.depth_folder,
        masks_name=config.data.masks_folder, scale_factors=config.data.scale_factors,
        num_context_views=config.data.context_views, target_view=config.data.target_view,
        max_steps=[config.train.steps] * len(config.data.scale_factors), antialiased=True,
        fix_opacity=True, fix_scale=True, depth_dependant_scale=True,
        depth_slices=[(20, 20) if config.data.pagas_dtu else (100, 100)], early_stop=config.data.pagas_dtu,
        use_alpha_weight=True, use_color_grad_weight=True, log_every=-1, log_image_every=-1,
    )
    runner = upstream["Runner"](options)
    views = _output_views(config, _target_names(result))
    if any(view not in runner.trainset.indices for view in views):
        raise ValueError("PAGaS target view is outside the selected COLMAP views")
    first = _first_pending_view(views, result)
    if first is not None:
        if config.data.target_view is None:
            runner.cfg.starting_view = runner.trainset.starting_view = first
        # The parser has already saved COLMAP and cached the camera arrays.
        # DataLoader workers started with spawn need a picklable dataset.
        runner.parser.rec = None
        runner.train()
        if _first_pending_view(views, result) is not None:
            raise RuntimeError("PAGaS did not write valid depth maps for every selected view")
