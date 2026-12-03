"""Recipes for surface-bound refinement and joint neural SDF reconstruction."""

from dataclasses import dataclass, field

from ..config import DataConfig, DensifyConfig, ExportConfig, ModelConfig, RenderConfig, StudioConfig, TrainConfig
from .base import SurfaceMethod


@dataclass
class BoundData(DataConfig):
    parser: str = "bound-input"
    checkpoint: str = ""
    surface: str = ""
    initial_iteration: int = 7000
    gaussians_per_triangle: int = 1


@dataclass
class GeometryRenderConfig(RenderConfig):
    native_cuda: bool = False


@dataclass
class BoundConfig(StudioConfig):
    data: BoundData = field(default_factory=BoundData)
    render: GeometryRenderConfig = field(default_factory=GeometryRenderConfig)

    def validate(self):
        super().validate()
        if self.render.native_cuda and self.train.device.split(":")[0] != "cuda":
            raise ValueError("SuGaR render.native_cuda requires train.device=cuda")
        if (
            not self.data.surface
            or not self.data.checkpoint
            or type(self.data.gaussians_per_triangle) is not int
            or self.data.gaussians_per_triangle not in (1, 3, 4, 6)
        ):
            raise ValueError(
                "SuGaR requires a mesh, Gaussian checkpoint and 1, 3, 4 or 6 Gaussians per face"
            )
        if (
            type(self.data.initial_iteration) is not int
            or self.data.initial_iteration < 1
        ):
            raise ValueError("initial_iteration must be a positive integer")
        if (
            self.data.parser != "bound-input"
            or self.render.backend != "torch"
            or self.densify.enabled
            or self.model.appearance
        ):
            raise ValueError(
                "The bound surface uses fixed face topology, checkpoint cameras and the Studio torch renderer"
            )
        if self.export.kind not in ("gaussians", "method"):
            raise ValueError("SuGaR exports the bound surface and Gaussians together")
        return self


class SuGaR(SurfaceMethod):
    name = "sugar"
    rendering_mode = "ewa"
    description = "Mesh-bound Gaussian refinement with trainable shared vertices"
    exporter = "gaussians"

    @classmethod
    def default_config(cls):
        config = BoundConfig(method=cls.name)
        config.densify.enabled = False
        config.data.test_every = 0
        config.train.steps = 15000
        config.train.export_on_finish = False
        return config

    @classmethod
    def make_pipeline(cls, config):
        from .bound_gaussians import BoundPipeline

        return BoundPipeline(config, cls(config))

    def regularization(self, pipeline, sample, output, step):
        model = pipeline.model
        if not len(model.neighbors):
            return {}
        normal = model.frame()[1]
        a, b = model.neighbors.T
        cosine = (normal[a] * normal[b]).sum(-1)
        fold = 1 + cosine.where(model.aligned_edges, -cosine)
        return {"mesh_normal": self.config.loss.normal * fold.mean()}


@dataclass
class JointTrain(TrainConfig):
    gaussian_warmup: int = 15001
    sdf_rays: int = 256
    sdf_samples: int = 24


@dataclass
class JointExport(ExportConfig):
    mesh_resolution: int = 128


@dataclass
class JointModel(ModelConfig):
    architecture: str = "scaffold-grid"
    geometry_profile: str = "tnt"
    hash_log2_size: int = 21


def restore_gsdf_architecture(model):
    if isinstance(model, dict) and "architecture" not in model:
        grid_settings = "geometry_profile" in model or "hash_log2_size" in model
        model["architecture"] = "scaffold-grid" if grid_settings else "legacy-fourier"


@dataclass
class JointDensify(DensifyConfig):
    stat_start: int = 500
    growing_weight: float = 0.00015


@dataclass
class JointConfig(StudioConfig):
    model: JointModel = field(default_factory=JointModel)
    render: GeometryRenderConfig = field(default_factory=GeometryRenderConfig)
    densify: JointDensify = field(default_factory=JointDensify)
    train: JointTrain = field(default_factory=JointTrain)
    export: JointExport = field(default_factory=JointExport)

    def validate(self):
        super().validate()
        if self.model.architecture not in ("legacy-fourier", "scaffold-fourier", "scaffold-grid"):
            raise ValueError("Unknown GSDF model architecture")
        if self.render.native_cuda and (
            self.model.architecture != "scaffold-grid" or self.train.device.split(":")[0] != "cuda"
        ):
            raise ValueError("GSDF render.native_cuda requires scaffold-grid and train.device=cuda")
        if self.model.geometry_profile not in ("tnt", "db", "mipnerf360", "stump", "dtu"):
            raise ValueError("Unknown GSDF foreground geometry profile")
        if type(self.model.hash_log2_size) is not int or not 1 <= self.model.hash_log2_size <= 21:
            raise ValueError("GSDF hash_log2_size must be an integer from 1 through 21")
        if type(self.densify.stat_start) is not int or self.densify.stat_start < 0 or self.densify.growing_weight < 0:
            raise ValueError("Invalid GSDF offset observation start or SDF growth weight")
        settings = (
            self.train.gaussian_warmup,
            self.train.sdf_rays,
            self.train.sdf_samples,
            self.export.mesh_resolution,
        )
        if any(type(value) is not int for value in settings):
            raise ValueError(
                "GSDF warmup, ray counts, and mesh resolution must be integers"
            )
        if (
            self.train.gaussian_warmup < 0
            or self.train.sdf_rays < 1
            or self.train.sdf_samples < 4
        ):
            raise ValueError("Invalid GSDF warmup or ray sampling settings")
        if (
            self.render.backend != "torch"
            or self.export.mesh_resolution < 4
            or self.model.appearance
        ):
            raise ValueError(
                "GSDF requires the Studio renderer and an SDF grid of at least 4"
            )
        if self.export.kind not in ("method", "mesh", "gsdf", "gaussians"):
            raise ValueError("GSDF exports its neural mesh or Gaussian representation")
        return self

    def to_dict(self):
        record = super().to_dict()
        # Older checkpoints have neither model option. Defaults are implicit,
        # and their actual saved tensors determine the original SDF architecture.
        for name in ("geometry_profile", "hash_log2_size"):
            if record["model"][name] == getattr(JointModel, name):
                record["model"].pop(name)
        for name in ("stat_start", "growing_weight"):
            if record["densify"][name] == getattr(JointDensify, name):
                record["densify"].pop(name)
        return record


class GSDF(SurfaceMethod):
    name = exporter = "gsdf"
    rendering_mode = "scaffold"
    description = "Joint view-conditioned Gaussian anchors and neural SDF"

    @classmethod
    def default_config(cls):
        config = JointConfig(method=cls.name)
        config.train.steps = config.train.gaussian_warmup + 30000
        config.densify.start, config.densify.stop = 1500, 30000
        config.render.background = (0.0, 0.0, 0.0)
        config.train.means_lr = config.train.means_lr_final = 0.0
        config.train.features_lr = 0.0075
        config.train.scales_lr = 0.007
        config.loss.geometric_start = 5000
        config.loss.prior_depth = 0.5
        config.loss.normal = 0.01
        config.train.export_on_finish = False
        config.data.test_every = 0
        return config

    @classmethod
    def make_pipeline(cls, config):
        from .joint_sdf import JointPipeline

        return JointPipeline(config, cls(config))
