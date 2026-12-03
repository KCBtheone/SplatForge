"""Studio recipe for the upstream 2D Gaussian Splatting trainer."""

from argparse import ArgumentParser
from dataclasses import dataclass, field
import json
import math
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
class TwoDGSRenderConfig:
    backend: str = "2dgs-cuda"
    depth_ratio: float = 0.0
    normals: str = "studio"


@dataclass
class TwoDGSTrainConfig:
    output: str = "outputs/2dgs"
    device: str = "cuda"
    steps: int = 30_000
    checkpoint_every: int = 5_000
    distortion_weight: float = 0.0


@dataclass
class TwoDGSExportConfig:
    kind: str = "mesh"
    voxel_size: float = -1.0
    depth_trunc: float = -1.0


@dataclass
class TwoDGSConfig:
    method: str = "2dgs"
    data: ColmapConfig = field(default_factory=ColmapConfig)
    render: TwoDGSRenderConfig = field(default_factory=TwoDGSRenderConfig)
    train: TwoDGSTrainConfig = field(default_factory=TwoDGSTrainConfig)
    export: TwoDGSExportConfig = field(default_factory=TwoDGSExportConfig)

    to_dict = StudioConfig.to_dict
    save = StudioConfig.save

    def validate(self):
        for key in ("source", "source_root"):
            if not isinstance(getattr(self.data, key), str) or not getattr(self.data, key):
                raise ValueError(f"2DGS requires data.{key}")
        if type(self.data.downscale) is not int or self.data.downscale not in (1, 2, 4, 8):
            raise ValueError("2DGS supports downscale factors 1, 2, 4 and 8")
        if self.render.backend != "2dgs-cuda" or self.render.normals not in ("studio", "upstream"):
            raise ValueError("2DGS requires 2dgs-cuda and studio or upstream normals")
        if not isinstance(self.render.depth_ratio, (int, float)) or not 0 <= self.render.depth_ratio <= 1:
            raise ValueError("render.depth_ratio must be in [0, 1]")
        if not isinstance(self.train.device, str) or not re.fullmatch(r"cuda(?::[0-9]+)?", self.train.device):
            raise ValueError("2DGS requires train.device=cuda or cuda:N")
        if type(self.train.steps) is not int or self.train.steps < 1:
            raise ValueError("train.steps must be a positive integer")
        if type(self.train.checkpoint_every) is not int or self.train.checkpoint_every < 0:
            raise ValueError("train.checkpoint_every must be a nonnegative integer")
        if not isinstance(self.train.distortion_weight, (int, float)) or not (
            math.isfinite(self.train.distortion_weight) and self.train.distortion_weight >= 0
        ):
            raise ValueError("train.distortion_weight must be finite and nonnegative")
        if self.export.kind not in ("mesh", "method", "gaussians"):
            raise ValueError("2DGS exports a TSDF mesh or Gaussians")
        for key in ("voxel_size", "depth_trunc"):
            value = getattr(self.export, key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or not (value == -1 or value > 0):
                raise ValueError(f"export.{key} must be positive or -1 for automatic sizing")
        return self


class TwoDGS:
    name = "2dgs"
    description = "2D Gaussian Splatting with perspective-correct surfel rasterization"
    exporter = "tsdf-open3d"
    requires_prior = False

    @classmethod
    def default_config(cls):
        return TwoDGSConfig()

    @classmethod
    def train_run(cls, config, resume=None):
        if resume not in (None, "latest"):
            raise ValueError("2DGS resumes the newest checkpoint with --resume latest")
        root = output_path(config.train.output)
        source = Path(config.data.source).expanduser().resolve(strict=True)
        upstream = Path(config.data.source_root).expanduser().resolve(strict=True)
        if not (upstream / "train.py").is_file() or not (upstream / "gaussian_renderer").is_dir():
            raise ValueError(f"{upstream} is missing the official 2DGS training sources")
        if not (source / "images").is_dir() or not (source / "sparse").is_dir():
            raise ValueError("2DGS needs a COLMAP scene with images/ and sparse/")
        config.train.output = str(root)
        config.data.source, config.data.source_root = str(source), str(upstream)
        settings = root / "config.yaml"
        training = root / "training"
        model = _gaussian_file(training, config.train.steps)
        with RunLock(root):
            checkpoint = None
            if resume:
                previous = load_config(settings)
                if previous.method != cls.name or previous.data != config.data or previous.render != config.render or (
                    previous.train.steps != config.train.steps
                    or previous.train.distortion_weight != config.train.distortion_weight
                ):
                    raise ValueError("Resume requires the original 2DGS scene, renderer and optimization schedule")
                checkpoints = {
                    int(path.stem.removeprefix("chkpnt")): path
                    for path in training.glob("chkpnt*.pth")
                    if path.stem.removeprefix("chkpnt").isdigit() and path.stat().st_size > 0
                }
                latest = max(checkpoints, default=0)
                if latest == config.train.steps and model.is_file():
                    return model
                if latest >= config.train.steps:
                    raise ValueError("2DGS final checkpoint has no corresponding Gaussian export")
                checkpoint = checkpoints.get(latest)
            elif any(path.name != "run.lock" for path in root.iterdir()):
                raise ValueError(f"{root} already has run files. Use --resume latest or a new output directory.")
            temporary = settings.with_suffix(".yaml.tmp")
            config.save(temporary)
            temporary.replace(settings)
            _launch(config, training, "train", str(checkpoint) if checkpoint else "")
            if not model.is_file() or not (training / f"chkpnt{config.train.steps}.pth").is_file():
                raise RuntimeError("2DGS did not write the final Gaussian PLY and training checkpoint")
        return model

    @classmethod
    def export_run(cls, config, root, device=None):
        if device:
            config.train.device = device
            config.validate()
        root = output_path(root)
        training = root / "training"
        model = _gaussian_file(training, config.train.steps)
        with RunLock(root):
            if not model.is_file():
                raise FileNotFoundError(model)
            if config.export.kind == "gaussians":
                return {"exporter": "gaussians", "path": str(model)}
            _launch(config, training, "mesh")
            mesh = training / "train" / f"ours_{config.train.steps}" / "fuse_post.ply"
            if not mesh.is_file():
                raise RuntimeError("2DGS did not write a post-processed TSDF mesh")
            return {"exporter": cls.exporter, "path": str(mesh)}


def _gaussian_file(training, step):
    return training / "point_cloud" / f"iteration_{step}" / "point_cloud.ply"


def _launch(config, training, action, checkpoint=""):
    subprocess.run([
        sys.executable, "-c", "from splatforge.studio.methods.twodgs import _run; _run()",
        action, json.dumps(config.to_dict()), str(training), checkpoint,
    ], cwd=config.data.source_root, check=True, stdout=sys.stderr if action == "mesh" else None)


def _depth_normals(view, depth):
    """World-space normals with the 2DGS pixel grid and zero border."""
    import torch
    import torch.nn.functional as F

    from ...providers.torch.gaussian.reference import pixel_rays

    width, height = view.image_width, view.image_height
    if width < 3 or height < 3:
        return depth[0, ..., None].expand(-1, -1, 3) * 0
    camera_to_world = torch.linalg.inv(view.world_view_transform.T)
    projection = camera_to_world.T @ view.full_proj_transform
    viewport = depth.new_tensor([
        [width / 2, 0, 0], [0, height / 2, 0], [0, 0, 0],
        [(width + 1) / 2, (height + 1) / 2, 1],
    ])
    intrinsics = (projection[:3] @ viewport).T
    # The shared pixel-ray operator samples at half-index centers.
    rays = pixel_rays(intrinsics, width=width, height=height)
    points = (depth[0, ..., None] * rays) @ camera_to_world[:3, :3].T
    row_difference = points[2:, 1:-1] - points[:-2, 1:-1]
    column_difference = points[1:-1, 2:] - points[1:-1, :-2]
    normals = F.normalize(torch.linalg.cross(row_difference, column_difference), dim=-1)
    return F.pad(normals, (0, 0, 1, 1, 1, 1))


def _run():
    import torch

    action, payload, destination, checkpoint = sys.argv[1:]
    config = update_dataclass(TwoDGSConfig(), json.loads(payload)).validate()
    if not torch.cuda.is_available():
        raise RuntimeError("2DGS needs CUDA-enabled PyTorch and a visible CUDA device")
    device = "cuda:0" if config.train.device == "cuda" else config.train.device
    source = Path(config.data.source_root)
    sys.path.insert(0, str(source))
    from utils.general_utils import safe_state

    safe_state(False)
    torch.cuda.set_device(device)
    if config.render.normals == "studio":
        import gaussian_renderer

        gaussian_renderer.depth_to_normal = _depth_normals
    model_args = ["-s", config.data.source, "-m", destination, "-r", str(config.data.downscale)]
    render_args = ["--depth_ratio", str(config.render.depth_ratio)]
    if action == "mesh":
        sys.argv = [str(source / "render.py"), *model_args, *render_args, "--skip_train", "--skip_test",
                    "--iteration", str(config.train.steps), "--voxel_size", str(config.export.voxel_size),
                    "--depth_trunc", str(config.export.depth_trunc)]
        runpy.run_path(sys.argv[0], run_name="__main__")
        return

    upstream = runpy.run_path(str(source / "train.py"))
    parser = ArgumentParser()
    model = upstream["ModelParams"](parser)
    pipeline = upstream["PipelineParams"](parser)
    options = upstream["OptimizationParams"](parser)
    args = parser.parse_args([*model_args, *render_args, "--iterations", str(config.train.steps),
                              "--lambda_dist", str(config.train.distortion_weight)])
    interval = config.train.checkpoint_every
    checkpoints = list(range(interval, config.train.steps, interval)) if interval else []
    upstream["training"](
        model.extract(args), options.extract(args), pipeline.extract(args), [], [config.train.steps],
        [*checkpoints, config.train.steps], checkpoint or None,
    )
