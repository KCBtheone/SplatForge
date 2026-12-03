from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..losses import normal_consistency, paper_photometric_loss, surface_depth_geometry
from .base import SurfaceMethod
from ..config import ExportConfig


@dataclass
class GOFExportConfig(ExportConfig):
    seed_opacity_min: float = 0.0
    frustum_near: float = 0.02
    frustum_far: float = 1e6
    filter_mesh: bool = False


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
        if config.render.backend == "gof-rays":
            from .surface_pipeline import SurfacePipeline

            return SurfacePipeline(config, cls(config))
        return super().make_pipeline(config)

    @classmethod
    def default_config(cls):
        config = super().default_config()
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
