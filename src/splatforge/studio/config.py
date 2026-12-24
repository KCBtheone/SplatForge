"""Strict, serializable configurations; algorithm choices are explicit."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class DataConfig:
    source: str = ""
    parser: str = "auto"
    downscale: int = 2
    images: str = "images"
    masks: str = "masks"
    priors: str = "priors"
    prior_kind: str = "metric"
    test_every: int = 8
    cache_images: int = 8
    init_points: int = 100_000
    init_from_priors: bool = False
    init_mask_filter: str = "none"
    init_min_mask_views: int = 2


@dataclass
class RenderConfig:
    backend: str = "torch"
    tile_size: int = 16
    sigma_extent: float = 3.0
    eps2d: float = 0.3
    near: float = 0.01
    far: float = 10000.0
    background: tuple[float, float, float] = (1.0, 1.0, 1.0)
    antialiased: bool = False
    tile_batch_size: int = 64
    tile_event_budget: int = 1_048_576
    ordered_adjoint_build_directory: str = ""
    replay_transmittance: bool = False


@dataclass
class ModelConfig:
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    opacity: float = 0.1
    initial_scale: float = 1.0
    appearance: bool = False
    paper_decoupled_appearance: bool = False
    paper_sh_lr_split: bool = False


@dataclass
class LossConfig:
    ssim: float = 0.2
    depth_distortion: float = 100.0
    normal: float = 0.05
    radegs_normalize_numerator: bool = False
    geometric_start: int = 1000
    prior_depth: float = 0.1
    ambiguity_normal: float = 0.1
    ambiguity_start: int = 7000
    ambiguity_upper: float = 0.05
    ambiguity_lower: float = 0.10
    trunc_sigma: float = 2.0
    ray_color: float = 1e-5
    ray_color_stop: int = 15000
    multiview: float = 0.0
    multiview_geometry: float = 0.03
    multiview_photometric: float = 0.15
    multiview_pixel_threshold: float = 1.0
    patch_radius: int = 3
    patch_stride: int = 4


@dataclass
class DensifyConfig:
    enabled: bool = True
    start: int = 500
    stop: int = 15000
    interval: int = 100
    gradient_threshold: float = 0.0002
    prune_opacity: float = 0.005
    max_gaussians: int = 2_000_000
    reset_opacity_every: int = 3000
    absolute_gradients: bool = False
    gradient_space: str = "ndc"
    grow_scale_fraction: float = 0.01
    prune_scale_fraction: float = 0.1


@dataclass
class TrainConfig:
    output: str = "outputs/run"
    device: str = "cuda"
    steps: int = 30000
    seed: int = 42
    means_lr: float = 0.00016
    means_lr_final: float = 0.0000016
    spatial_lr_scale: str = "camera-radius"
    features_lr: float = 0.0025
    opacity_lr: float = 0.05
    scales_lr: float = 0.005
    quats_lr: float = 0.001
    appearance_lr: float = 0.001
    checkpoint_every: int = 1000
    eval_every: int = 1000
    log_every: int = 10
    retain_checkpoints: int = 2
    export_on_finish: bool = True


@dataclass
class ExportConfig:
    kind: str = "method"
    voxel_size: float = 0.004
    truncation: float = 0.016
    depth_max: float = 10000.0
    alpha_min: float = 0.5
    level: float = 0.5
    binary_steps: int = 8
    query_chunk: int = 1024
    gaussian_chunk: int = 512
    max_gaussians: int | None = None
    seed_opacity_min: float = 0.05
    tetra_extent: float = 3.0
    tsdf_backend: str = "adaptive"
    min_component_faces: int = 0
    mask_background: bool = False


@dataclass
class StudioConfig:
    method: str = "radegs"
    data: DataConfig = field(default_factory=DataConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    densify: DensifyConfig = field(default_factory=DensifyConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

    def validate(self):
        if not self.data.source:
            raise ValueError("data.source is required")
        if type(self.loss.radegs_normalize_numerator) is not bool:
            raise ValueError("radegs_normalize_numerator must be boolean")
        if self.loss.radegs_normalize_numerator and self.method != "radegs":
            raise ValueError("Normalized normal numerator is RaDe-only")
        milo_dtu = self.method == "milo" and self.render.backend == "cuda-milo" and getattr(self, "author_recipe", False)
        if self.model.paper_decoupled_appearance and ((self.method != "radegs" and not milo_dtu) or self.model.appearance):
            raise ValueError("Paper decoupled appearance requires RaDe-GS or MILo DTU without affine appearance")
        ambi_dtu = self.method == "ambisur" and getattr(self, "author_recipe", False)
        if (self.model.paper_sh_lr_split and not milo_dtu and not ambi_dtu
                and self.method not in ("radegs", "vcrgaus", "qgs", "2dgs", "sof", "gggs", "gof")):
            raise ValueError("This method does not support split SH learning rates")
        for name, value in (
            ("data.downscale", self.data.downscale),
            ("train.steps", self.train.steps),
            ("data.cache_images", self.data.cache_images),
            ("data.init_points", self.data.init_points),
            ("data.init_min_mask_views", self.data.init_min_mask_views),
            ("render.tile_size", self.render.tile_size),
            ("render.tile_batch_size", self.render.tile_batch_size),
            ("render.tile_event_budget", self.render.tile_event_budget),
            ("densify.max_gaussians", self.densify.max_gaussians),
            ("export.query_chunk", self.export.query_chunk),
            ("export.gaussian_chunk", self.export.gaussian_chunk),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.data.test_every < 0 or self.train.retain_checkpoints < 1:
            raise ValueError(
                "test_every must be >=0 and at least one checkpoint retained"
            )
        if self.train.log_every < 1 or self.densify.interval < 1:
            raise ValueError("log_every and densify.interval must be positive")
        if self.densify.start < 0 or self.densify.stop < self.densify.start:
            raise ValueError("densification start/stop are invalid")
        native_proxy = self.method == "qgs" and getattr(self.render, "behavior", None) == "author"
        if self.densify.gradient_space not in ("ndc", "pixel") and not (native_proxy and self.densify.gradient_space == "renderer"):
            raise ValueError("densification gradient_space must be ndc, pixel, or renderer for QGS")
        if self.train.spatial_lr_scale not in ("camera-radius", "unit"):
            raise ValueError("spatial_lr_scale must be camera-radius or unit")
        grow, prune = self.densify.grow_scale_fraction, self.densify.prune_scale_fraction
        if not 0 < grow <= prune or (grow == prune and self.method != "vcrgaus"):
            raise ValueError(
                "densification scale fractions must be positive and ordered"
            )
        if (
            not 0 <= self.loss.ssim <= 1
            or self.loss.patch_stride < 1
            or self.loss.patch_radius < 0
        ):
            raise ValueError("SSIM weight and patch sampling settings are invalid")
        if not 0 <= self.model.sh_degree <= 3 or not 0 < self.model.opacity < 1:
            raise ValueError("SH degree must be 0..3; opacity must be in (0,1)")
        if not (
            0 <= self.loss.ambiguity_lower < 1 and 0 <= self.loss.ambiguity_upper < 1
        ):
            raise ValueError("ambiguity quantiles must be in [0,1)")
        if not 0 < self.render.near < self.render.far:
            raise ValueError("render near/far bounds invalid")
        auto_mesh = self.method == "2dgs" and self.export.tsdf_backend == "open3d-surface"
        if self.loss.trunc_sigma <= 0 or any(
            value <= 0 and not (auto_mesh and value == -1)
            for value in (self.export.truncation, self.export.voxel_size)
        ):
            raise ValueError("truncation and voxel sizes must be positive")
        if self.data.prior_kind not in ("metric", "mono"):
            raise ValueError("prior_kind must be metric or mono")
        if self.data.init_mask_filter not in ("none", "training-masks"):
            raise ValueError("init_mask_filter must be none or training-masks")
        if self.data.init_from_priors and self.data.init_mask_filter != "none":
            raise ValueError(
                "prior initialization already uses training masks; do not also filter COLMAP seeds"
            )
        if self.export.max_gaussians is not None and self.export.max_gaussians < 4:
            raise ValueError("explicit export.max_gaussians must be >=4")
        if len(self.render.background) != 3:
            raise ValueError("background must have three channels")
        return self

    def to_dict(self):
        return asdict(self)

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8"
        )


def update_dataclass(target, values: dict[str, Any]):
    definitions = {item.name: item for item in fields(target)}
    for name, value in values.items():
        if name not in definitions:
            raise ValueError(
                f"unknown configuration field {type(target).__name__}.{name}"
            )
        current = getattr(target, name)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ValueError(f"{name} must be a mapping")
            update_dataclass(current, value)
        else:
            setattr(target, name, tuple(value) if isinstance(current, tuple) else value)
    return target


def restore_surface_loss_settings(record):
    """Restore the weights and shared start from a saved first-preview run."""
    if not {"method", "data", "train", "render", "model", "loss", "densify", "export"} <= record.keys():
        return
    if record["method"] == "gsdf" and isinstance(record["render"], dict) and record["render"].get("backend") == "torch":
        from .methods.joint_recipes import restore_gsdf_architecture
        restore_gsdf_architecture(record["model"])
    if not isinstance(record["render"], dict) or record["render"].get("backend") != "surface-rays":
        return
    record["render"].setdefault("filter_3d", False)
    if "behavior" not in record["render"]:
        record["render"]["behavior"] = "preview"
        record["model"].setdefault("paper_sh_lr_split", False)
    loss = record["loss"]
    if not isinstance(loss, dict) or "geometric_start" not in loss or "normal_start" in loss:
        return
    loss["normal_start"] = None
    if record["method"] == "sof":
        loss.setdefault("smoothness", loss.get("normal", 0.05))
        loss["normal"] = 0.0
        loss.setdefault("solid_extent", 0.0)
        loss.setdefault("solid_opacity", 0.0)
    else:
        from .methods.surface_splats import SurfaceLossConfig

        defaults = SurfaceLossConfig()
        for key in ("smoothness", "solid_extent", "solid_opacity"):
            loss.setdefault(key, getattr(defaults, key))


def load_config(
    path: str | Path | None = None, *, method: str | None = None, overrides=()
):
    from .methods import recipe_for

    content = yaml.safe_load(Path(path).read_text(encoding="utf-8")) if path else {}
    if not isinstance(content or {}, dict):
        raise ValueError("configuration must be a mapping")
    if content:
        restore_surface_loss_settings(content)
    name = method or (content or {}).get("method", "radegs")
    render = (content or {}).get("render", {})
    if not isinstance(render, dict):
        raise ValueError("render must be a mapping")
    backend = render.get("backend")
    behavior = render.get("behavior")
    overrides = tuple(overrides)
    for override in overrides:
        key, separator, raw = override.partition("=")
        if key == "render.backend" and separator:
            backend = yaml.safe_load(raw)
        if key == "render.behavior" and separator:
            behavior = yaml.safe_load(raw)
    recipe = recipe_for(name, backend)
    from .methods.surface_splats import SurfaceSplat
    if behavior is not None and issubclass(recipe, SurfaceSplat):
        config = recipe.default_config(behavior=behavior)
    else:
        config = recipe.default_config()
    update_dataclass(config, content or {})
    if method:
        config.method = method
    for override in overrides:
        key, separator, raw = override.partition("=")
        if not separator:
            raise ValueError("overrides use dotted.path=value")
        owner = config
        parts = key.split(".")
        for part in parts[:-1]:
            if not hasattr(owner, part) or not is_dataclass(getattr(owner, part)):
                raise ValueError(f"unknown configuration path {key}")
            owner = getattr(owner, part)
        update_dataclass(owner, {parts[-1]: yaml.safe_load(raw)})
    if config.method != name:
        raise ValueError("Select the method before applying configuration overrides")
    if (name == "milo" and config.author_recipe and "steps" not in (content or {}).get("train", {})
            and not any(item.partition("=")[0] == "train.steps" for item in overrides)):
        config.train.steps = 30000
    return config.validate()
