"""Framework recipes for plane, quadric and stochastic Gaussian surfaces."""

from dataclasses import dataclass, field
import math

from ..config import LossConfig, RenderConfig, StudioConfig
from .base import SurfaceMethod


@dataclass
class SurfaceRenderConfig(RenderConfig):
    backend: str = "surface-rays"
    behavior: str = "author"
    depth_ratio: float = 0.0
    filter_3d: bool = False
    native_cuda: bool = False


@dataclass
class SurfaceLossConfig(LossConfig):
    normal_start: int | None = None
    solid_opacity: float = 0.004
    solid_extent: float = 0.1
    smoothness: float = 0.01


@dataclass
class SurfaceConfig(StudioConfig):
    render: SurfaceRenderConfig = field(default_factory=SurfaceRenderConfig)
    loss: SurfaceLossConfig = field(default_factory=SurfaceLossConfig)

    def validate(self):
        super().validate()
        if self.render.behavior not in ("author", "preview"):
            raise ValueError("surface-rays behavior must be author or preview")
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
            color_edges = _edge_magnitude(sample["image"])
            normal_edges = _edge_magnitude(output.normals)
            terms["surface_normal_smoothness"] = self.config.loss.smoothness * (normal_edges * (-color_edges).exp()).mean()
            terms["solid_opacity"] = self.config.loss.solid_opacity * (output.alpha - .5).square().mean()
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
            factor = 1 / (1 + math.exp(-10)) if qgs else 1.
            terms["surface_normal"] = self.config.loss.normal * factor * ((3 if qgs else 1) - alignment).mean()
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
        return {"photometric": paper_photometric_loss(rgb, sample["image"], self.config.loss.ssim)}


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
