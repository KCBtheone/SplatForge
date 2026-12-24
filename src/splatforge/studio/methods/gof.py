from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..losses import normal_consistency, paper_photometric_loss, surface_depth_geometry
from .base import SurfaceMethod
from ..config import ExportConfig, StudioConfig


@dataclass
class GOFExportConfig(ExportConfig):
    seed_opacity_min: float = 0.0
    frustum_near: float = 0.02
    frustum_far: float = 1e6
    filter_mesh: bool = False


@dataclass
class GOFConfig(StudioConfig):
    author_recipe: bool = False
    # The upstream DTU script overrides both defaults of the training entry.
    gof_profile: str = "dtu"
    # Earlier Studio checkpoints differentiated the regularized ray scale.
    gof_scale_gradient: str = "analytic"
    gof_ray_form: str = "centered"
    gof_camera_sampling: str = "shuffle"

    def validate(self):
        if type(self.author_recipe) is not bool or self.author_recipe != (
            self.render.backend == "cuda-gof-dtu"
        ):
            raise ValueError("GOF author_recipe and cuda-gof-dtu must be selected together")
        if self.gof_profile not in ("dtu", "train-defaults") or (
            not self.author_recipe and self.gof_profile != "dtu"
        ):
            raise ValueError("GOF train-defaults requires cuda-gof-dtu with author_recipe=true")
        if self.gof_scale_gradient not in ("analytic", "author") or (
            not self.author_recipe and self.gof_scale_gradient != "analytic"
        ):
            raise ValueError("GOF scale gradient must be analytic or, on cuda-gof-dtu, author")
        if self.gof_ray_form not in ("centered", "quadratic") or (
            self.gof_ray_form == "quadratic" and self.gof_scale_gradient != "author"
        ):
            raise ValueError("GOF quadratic ray form requires the author scale gradient")
        if self.gof_camera_sampling not in ("shuffle", "author") or (
            self.gof_camera_sampling == "author" and not self.author_recipe
        ):
            raise ValueError("GOF author camera sampling requires cuda-gof-dtu")
        if self.author_recipe:
            if (self.model.appearance or self.model.paper_decoupled_appearance
                    or self.model.sh_degree != 3 or self.data.init_from_priors
                    or self.data.init_mask_filter != "none" or self.loss.multiview):
                raise ValueError("GOF DTU requires COLMAP seeds, degree 3 and profile-specific appearance")
            self.model.paper_sh_lr_split = True
            self.render.background = (0., 0., 0.)
            self.render.near, self.render.far = .2, 100.
            self.render.eps2d = 0.
            self.loss.geometric_start = 15000
            self.loss.depth_distortion = 1000. if self.gof_profile == "dtu" else 100.
            self.loss.normal = .05
            self.export.binary_steps = 8
            self.export.seed_opacity_min = 0.
        return super().validate()


class GOF(SurfaceMethod):
    name = "gof"
    description = (
        "Ray-Gaussian opacity field with adaptive tetrahedral level-set extraction"
    )
    rendering_mode = "gof"
    exporter = "gof"
    author_defaults = True

    @classmethod
    def make_pipeline(cls, config):
        if getattr(config, "author_recipe", False):
            from ..gof_recipe import DTUPipeline, update

            method = cls(config)
            method.training_step = update
            return DTUPipeline(config, method)
        if config.render.backend == "gof-rays":
            from .surface_pipeline import SurfacePipeline

            return SurfacePipeline(config, cls(config))
        return super().make_pipeline(config)

    @classmethod
    def default_config(cls):
        config = GOFConfig(method=cls.name)
        if cls.author_defaults:
            config.render.backend = "gof-rays"
            config.render.background = (0.0, 0.0, 0.0)
            config.render.eps2d = 0.0
            config.render.near = 0.2
            config.loss.geometric_start = 15000
            config.export = GOFExportConfig()
        config.densify.absolute_gradients = True
        config.densify.prune_opacity = 0.05
        return config

    def regularization(self, pipeline, sample, output, step):
        if self.photometric_only(step):
            return {}
        if self.config.render.backend == "gof-rays":
            from ..vcr_renderer import centred_intrinsic

            depth_normal, _ = surface_depth_geometry(
                output.depth[..., 0],
                centred_intrinsic(sample["camera"]).to(output.depth),
            )
            render_normal = F.normalize(output.normal_numerator, dim=-1)
            return {
                "depth_distortion": self.config.loss.depth_distortion
                * output.distortion_l2.mean(),
                "normal_consistency": self.config.loss.normal
                * (1 - (render_normal * depth_normal).sum(-1)).mean(),
            }
        return {
            "depth_distortion": self.config.loss.depth_distortion
            * output.distortion_l1.mean(),
            "normal_consistency": self.config.loss.normal
            * normal_consistency(
                output, sample["camera"], pipeline.ops, sample["mask"]
            ),
        }

    def photometric_only(self, step):
        iteration = step + 1 if self.config.render.backend == "gof-rays" else step
        return iteration < self.config.loss.geometric_start

    def losses(self, pipeline, sample, output, step):
        if self.config.render.backend != "gof-rays":
            return super().losses(pipeline, sample, output, step)
        image = pipeline.model.compensate(output.rgb, sample["index"])
        return {
            "photometric": paper_photometric_loss(
                image, sample["image"], self.config.loss.ssim
            )
        }


class PreviewGOF(GOF):
    author_defaults = False


def gof_depth_statistics(weights, depths):
    """GOF's camera-depth median and NDC distortion with its training adjoint."""
    mass = weights.sum(0)
    if weights.shape[0] == 0:
        return mass, mass
    accumulated = weights.cumsum(0) - weights
    rows = torch.arange(len(weights), device=mass.device)[:, None]
    last = torch.where((accumulated < 0.5) & (weights > 0), rows, -1).amax(
        0, keepdim=True
    )
    median = torch.where(last >= 0, depths.gather(0, last.clamp_min(0)), 0).squeeze(0)
    w = weights.detach()
    total = mass.detach()
    z = torch.where(w > 0, depths, 1.0)
    ndc = (1 - 0.2 / z) * (100 / 99.8)
    mean = (w * ndc).sum(0) / total.clamp_min(1e-12)
    variance = total * (w * (ndc - mean).square()).sum(0)
    normalized = variance.detach() / (total.square() + 1e-7)
    return median, normalized + (variance - variance.detach())
