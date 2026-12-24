"""Framework recipes for plane, quadric and stochastic Gaussian surfaces."""

from dataclasses import dataclass, field
import math

from ..config import DataConfig, LossConfig, RenderConfig, StudioConfig
from .base import SurfaceMethod


@dataclass
class SurfaceDataConfig(DataConfig):
    qgs_rgba_cache: bool = False
    sof_raw_rgba: bool = False
    gggs_raw_rgba: bool = False


@dataclass
class SurfaceRenderConfig(RenderConfig):
    backend: str = "surface-rays"
    behavior: str = "author"
    depth_ratio: float = 0.0
    filter_3d: bool = False
    native_cuda: bool = False
    fused_rasterizer: bool = False
    fused_projection: bool = False


@dataclass
class SurfaceLossConfig(LossConfig):
    normal_start: int | None = None
    solid_opacity: float = 0.004
    solid_extent: float = 0.1
    smoothness: float = 0.01


@dataclass
class SurfaceConfig(StudioConfig):
    author_recipe: bool = False
    data: SurfaceDataConfig = field(default_factory=SurfaceDataConfig)
    render: SurfaceRenderConfig = field(default_factory=SurfaceRenderConfig)
    loss: SurfaceLossConfig = field(default_factory=SurfaceLossConfig)

    def validate(self):
        super().validate()
        if self.render.behavior not in ("author", "preview"):
            raise ValueError("surface-rays behavior must be author or preview")
        if self.data.sof_raw_rgba and (self.method != "sof" or self.render.behavior != "author"):
            raise ValueError("sof_raw_rgba requires SOF author mode")
        if self.data.gggs_raw_rgba and (self.method != "gggs" or self.render.behavior != "author"):
            raise ValueError("gggs_raw_rgba requires GGGS author mode")
        if self.data.qgs_rgba_cache and (
            self.method != "qgs" or self.render.behavior != "author" or tuple(self.render.background) != (0., 0., 0.)
        ):
            raise ValueError("qgs_rgba_cache requires black-background QGS author mode")
        if self.author_recipe and (
            self.method not in ("2dgs", "qgs", "sof", "gggs") or self.render.behavior != "author" or self.train.steps > 30000
            or (self.method == "qgs" and not (self.data.qgs_rgba_cache and self.render.fused_rasterizer))
            or (self.method == "sof" and not (self.data.sof_raw_rgba and self.render.fused_rasterizer
                and self.render.filter_3d and self.model.paper_sh_lr_split))
            or (self.method == "gggs" and not (self.data.gggs_raw_rgba and self.render.fused_rasterizer
                and self.render.filter_3d and self.model.paper_sh_lr_split and self.model.appearance))
        ):
            raise ValueError("author_recipe requires 2dgs, fused RGBA QGS, filtered fused SOF or GGGS with split SH and GGGS appearance, up to 30000 steps")
        if self.render.fused_rasterizer and (
            self.method not in ("2dgs", "qgs", "sof", "gggs") or not self.render.native_cuda
            or self.render.behavior != "author" or self.render.tile_size != 16
        ):
            raise ValueError("fused_rasterizer requires native CUDA author 2dgs, qgs, sof or gggs with tile_size=16")
        if self.method == "sof" and self.render.fused_rasterizer and self.loss.solid_extent:
            raise ValueError("SOF fused renderer supports the DTU recipe with loss.solid_extent=0")
        if self.render.fused_projection and (self.method != "gggs" or not self.render.fused_rasterizer):
            raise ValueError("fused_projection requires fused GGGS")
        if self.render.native_cuda and self.train.device.split(":")[0] != "cuda":
            raise ValueError("render.native_cuda requires train.device=cuda")
        if (
            self.render.backend != "surface-rays"
            or not 0 <= self.render.depth_ratio <= 1
        ):
            raise ValueError(
                "Surface splats require surface-rays and a depth ratio in [0,1]"
            )
        if self.loss.normal_start is not None and (
            type(self.loss.normal_start) is not int or self.loss.normal_start < 0
        ):
            raise ValueError("loss.normal_start must be a nonnegative iteration")
        if self.export.kind not in ("method", "mesh", "gaussians", "tsdf", self.method):
            raise ValueError(f"Unsupported {self.method} export {self.export.kind}")
        return self


class SurfaceSplat(SurfaceMethod):
    @classmethod
    def default_config(cls, *, behavior="author"):
        config = SurfaceConfig(method=cls.name)
        config.render.filter_3d = cls.name in ("sof", "gggs")
        config.render.behavior = behavior
        config.data.downscale = 1
        config.data.test_every = 0
        config.render.background = (0.0, 0.0, 0.0)
        config.render.near, config.render.far = 0.2, 100.0
        config.loss.depth_distortion = {
            "2dgs": 0.0,
            "qgs": 50000.0,
            "sof": 1000.0,
            "gggs": 0.0,
        }[cls.name]
        config.loss.geometric_start = {
            "2dgs": 3000,
            "qgs": 3000,
            "sof": 15000,
            "gggs": 7000,
        }[cls.name]
        if cls.name in ("qgs", "2dgs"):
            config.loss.normal_start = 7000
        if behavior == "author" and cls.name in ("qgs", "2dgs"):
            config.model.paper_sh_lr_split = True
            config.export.tsdf_backend = "open3d-surface"
            config.export.alpha_min = 0.
            config.export.mask_background = True
            config.export.min_component_faces = 50
            config.export.depth_max = 3.
        if behavior == "author" and cls.name == "2dgs":
            config.export.depth_max = config.export.voxel_size = config.export.truncation = -1.
        if behavior == "author" and cls.name in ("gggs", "sof"):
            config.export.seed_opacity_min = 0.
            if cls.name == "gggs":
                config.export.binary_steps = 10
                config.export.min_component_faces = 50
            else:
                config.export.tetra_extent = 3.33
                config.export.depth_max = 1e6
        if behavior == "author" and cls.name == "qgs":
            config.data.downscale = 2
            config.densify.grow_scale_fraction = .0001
            config.densify.gradient_threshold = .5
            config.densify.gradient_space = "renderer"
            config.loss.multiview = 1.
        if cls.name == "gggs":
            config.loss.multiview = 1.0
            config.loss.multiview_geometry = 0.02
            config.loss.multiview_photometric = 0.6
        config.train.export_on_finish = False
        return config

    @classmethod
    def make_pipeline(cls, config):
        from .surface_pipeline import SurfacePipeline

        return SurfacePipeline(config, cls(config))

    def regularization(self, pipeline, sample, output, step):
        gggs_author = self.name == "gggs" and self.config.render.behavior == "author"
        sof_author = self.name == "sof" and self.config.render.behavior == "author"
        iteration = step + int(gggs_author or sof_author)
        if iteration < self.config.loss.geometric_start:
            return {}
        from ..losses import normal_consistency

        terms = {
            "distortion": self.config.loss.depth_distortion
            * output.distortion_l2.mean()
        }
        if (
            self.config.loss.normal_start is not None
            and iteration < self.config.loss.normal_start
        ):
            return terms
        if gggs_author:
            from .stochastic import _gggs_normals

            normal, valid = _gggs_normals(sample["camera"], output.depth.movedim(-1, 0))
            error = 1 - (normal.movedim(0, -1) * output.normals).sum(-1)
            terms["surface_normal_consistency"] = self.config.loss.normal * error.masked_fill(~valid[0], 0.).mean()
        elif sof_author:
            from ..losses import surface_depth_geometry
            from ..vcr_renderer import centred_intrinsic
            from .stochastic import _edge_magnitude

            camera = sample["camera"]
            depth_normal, _ = surface_depth_geometry(output.depth[..., 0], centred_intrinsic(camera).to(camera.K))
            alignment = (output.normals * depth_normal).sum(-1)
            terms["surface_normal_consistency"] = self.config.loss.normal * (1 - alignment).mean()
            if not (self.config.loss.smoothness or self.config.loss.solid_opacity or self.config.loss.solid_extent):
                return terms
            color_edges = _edge_magnitude(sample["image"])
            normal_edges = _edge_magnitude(output.normals)
            terms["surface_normal_smoothness"] = self.config.loss.smoothness * (normal_edges * (-color_edges).exp()).mean()
            terms["solid_opacity"] = self.config.loss.solid_opacity * (output.alpha - .5).square().mean()
            if self.config.loss.solid_extent:
                terms["solid_extent"] = self.config.loss.solid_extent * output.solid_extent.mean()
        elif self.name in ("sof", "gggs"):
            from ..losses import masked_mean

            normal, valid = pipeline.ops(
                "geometry.depth_normals@1", output.depth[..., 0], sample["camera"].K
            )
            mask = valid & (sample["mask"][..., 0] > 0)
            if self.name == "sof":
                from .stochastic import _edge_magnitude

                edge = _edge_magnitude(sample["image"])
                smooth = _edge_magnitude(output.normals)
                terms["surface_normal_smoothness"] = (
                    self.config.loss.smoothness * (smooth * (-edge).exp()).mean()
                )
                terms["solid_opacity"] = (
                    self.config.loss.solid_opacity
                    * (output.alpha - 0.5).square().mean()
                )
                terms["solid_extent"] = (
                    self.config.loss.solid_extent * output.solid_extent.mean()
                )
            terms["surface_normal_consistency"] = self.config.loss.normal * masked_mean(
                1 - (normal * output.normals).sum(-1), mask
            )
        elif self.config.render.behavior == "author":
            from ..losses import surface_depth_geometry

            qgs = self.name == "qgs"
            camera = sample["camera"]
            if qgs:
                intrinsics = camera.K
            else:
                from ..vcr_renderer import centred_intrinsic
                intrinsics = centred_intrinsic(camera).to(camera.K)
            normal, _ = surface_depth_geometry(output.depth[..., 0], intrinsics, integer_pixels=not qgs)
            alignment = (output.normal_numerator * normal).sum(-1) * output.alpha[..., 0].detach()
            # In QGS's default profile the curvature log floor is above its
            # clamp ceiling of -10, so every pixel has the same weight.
            if qgs and self.config.author_recipe:
                # Supervise normals inside the observed silhouette with detached curvature weights.
                alignment = (output.normal_numerator * normal).sum(-1) * sample["mask"][..., 0]
                log_k = output.surface_curvature[..., 0].clamp_min(1.e-4).log().clamp_max(-5.)
                factor = (-log_k).sigmoid()
            else:
                factor = 1 / (1 + math.exp(-10)) if qgs else 1.
            terms["surface_normal"] = self.config.loss.normal * (factor * ((3 if qgs else 1) - alignment)).mean()
        else:
            terms["surface_normal"] = self.config.loss.normal * normal_consistency(
                output, sample["camera"], pipeline.ops, sample["mask"]
            )
        return terms

    def losses(self, pipeline, sample, output, step):
        if self.config.render.behavior == "preview":
            return super().losses(pipeline, sample, output, step)
        from ..losses import paper_photometric_loss

        rgb = pipeline.model.compensate(output.rgb, sample["index"])
        terms = {"photometric": paper_photometric_loss(rgb, sample["image"], self.config.loss.ssim)}
        if self.name == "qgs" and self.config.author_recipe:
            terms["silhouette"] = .05 * (output.alpha - sample["mask"]).abs().mean()
        return terms


class TwoDGS(SurfaceSplat):
    name = rendering_mode = "2dgs"
    description = "Perspective-correct oriented Gaussian disks"


class QGS(SurfaceSplat):
    name = rendering_mode = "qgs"
    description = "Signed quadratic Gaussian patches with geodesic kernels"


class SOF(SurfaceSplat):
    name = rendering_mode = exporter = "sof"
    description = "Stochastic opaque Gaussian field with one-sided ray vacancy"


class GGGS(SurfaceSplat):
    name = rendering_mode = exporter = "gggs"
    description = "Gaussian geometry from symmetric ray transmittance"

    def photometric_only(self, step):
        return step + 1 < self.config.loss.geometric_start

    def losses(self, pipeline, sample, output, step):
        if not self.config.author_recipe:
            return super().losses(pipeline, sample, output, step)
        from ..vcr_losses import reference_ssim_loss

        rgb = pipeline.model.compensate(output.rgb, sample["index"])
        weight = self.config.loss.ssim
        distance = (rgb - sample["image"]).abs().mean()
        return {"photometric": (1-weight)*distance + weight*reference_ssim_loss(output.rgb, sample["image"])}
