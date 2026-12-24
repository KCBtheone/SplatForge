from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..config import StudioConfig
from ..losses import masked_mean, normal_consistency, patch_depth_loss
from ..renderers import GaussianView
from .base import SurfaceMethod


@dataclass
class AmbiSuRConfig(StudioConfig):
    author_recipe: bool = False
    fused_patch_match: bool = False
    ambisur_camera_sampling: str = "shuffle"

    def validate(self):
        if type(self.author_recipe) is not bool:
            raise ValueError("author_recipe must be boolean")
        if self.ambisur_camera_sampling not in ("shuffle", "author"):
            raise ValueError("ambisur_camera_sampling must be shuffle or author")
        if self.ambisur_camera_sampling == "author" and not self.author_recipe:
            raise ValueError("Interleaved camera sampling requires author_recipe=true")
        if type(self.fused_patch_match) is not bool or (self.fused_patch_match and
                (not self.author_recipe or self.loss.patch_radius != 3)):
            raise ValueError("fused_patch_match requires the AmbiSuR author recipe with a 7x7 patch")
        if self.render.backend == "cuda-ambisur-shared" and not self.author_recipe:
            raise ValueError("cuda-ambisur-shared requires author_recipe=true")
        if self.author_recipe:
            if self.render.antialiased or self.render.ordered_adjoint_build_directory:
                raise ValueError("AmbiSuR DTU uses its own filtered covariance and rasterizer")
            if self.train.steps > 30_000:
                raise ValueError("The AmbiSuR DTU update schedule ends at step 30000")
            if self.render.backend != "cuda-ambisur-shared":
                raise ValueError("AmbiSuR author training requires cuda-ambisur-shared")
            if self.data.prior_kind != "metric" or not self.data.init_from_priors:
                raise ValueError("DTU author training needs the aligned DA3 depth inputs")
            if self.model.appearance or self.model.sh_degree != 3 or self.loss.trunc_sigma != 2:
                raise ValueError("DTU requires degree 3, no exposure model and truncation 2")
            # This preset is explicitly selected. Serialize the effective values
            # so the 6-group optimizer can never resume a legacy 5-group state.
            self.model.paper_sh_lr_split = True
            self.render.background = (0., 0., 0.)
            self.loss.normal = .015
            self.loss.multiview = 1.
            self.densify.start = 600
            self.densify.grow_scale_fraction = .001
            self.densify.max_gaussians = 6_000_000
        return super().validate()


class AmbiSuR(SurfaceMethod):
    name = "ambisur"
    description = "Truncated planar GS, color-only ray consistency, SH dual-end indication and isolated local geometry priors"
    rendering_mode = "ambisur"
    requires_prior = True

    @classmethod
    def default_config(cls):
        config = AmbiSuRConfig(method=cls.name)
        config.data.init_from_priors = True
        config.loss.depth_distortion = 0.0
        config.loss.normal = 0.05
        return config

    @classmethod
    def make_pipeline(cls, config):
        if getattr(config, "author_recipe", False):
            from ..ambisur_recipe import AuthorPipeline, author_update

            method = cls(config)
            method.training_step = author_update
            return AuthorPipeline(config, method)
        return super().make_pipeline(config)

    def selection(self, model, ops):
        with torch.no_grad():
            score = ops("gaussian.sh_ambiguity@1", model.sh)
            upper = self.config.loss.ambiguity_upper
            lower = self.config.loss.ambiguity_lower
            return (
                (score > torch.quantile(score, 1 - upper))
                if upper > 0
                else torch.zeros_like(score, dtype=torch.bool)
            ) | (
                (score < torch.quantile(score, lower))
                if lower > 0
                else torch.zeros_like(score, dtype=torch.bool)
            )

    def regularization(self, pipeline, sample, output, step):
        settings = self.config.loss
        terms = {}
        if step < settings.ray_color_stop:
            terms["ray_color"] = settings.ray_color * output.ray_color.mean()
        if step >= settings.geometric_start:
            prior = sample["prior_depth"]
            valid = (prior > 0) & torch.isfinite(prior) & (sample["mask"] > 0)
            if self.config.data.prior_kind == "metric":
                depth_loss = (
                    masked_mean((output.depth - prior).abs(), valid)
                    / pipeline.scene_scale
                )
            else:
                depth_loss = patch_depth_loss(output.depth, prior, valid)
            terms["prior_depth"] = settings.prior_depth * depth_loss
            terms["normal_consistency"] = settings.normal * normal_consistency(
                output, sample["camera"], pipeline.ops, sample["mask"]
            )
        if step >= settings.ambiguity_start:
            selected = self.selection(pipeline.model, pipeline.ops)
            isolated = GaussianView.from_model(pipeline.model).isolated_geometry(
                selected
            )
            if hasattr(pipeline.renderer, "render_training"):
                geometry = pipeline.renderer.render_training(
                    isolated, sample["camera"], selected=selected
                )
            else:
                geometry = pipeline.renderer.render(
                    isolated, sample["camera"], selected=selected
                )
            normal, valid = pipeline.ops(
                "geometry.depth_normals@1",
                geometry.depth.squeeze(-1),
                sample["camera"].K,
            )
            if "prior_normal" in sample:
                target = F.normalize(sample["prior_normal"], dim=-1)
                target_valid = torch.isfinite(target).all(-1) & (
                    target.square().sum(-1) > 0
                )
            else:
                target, target_valid = pipeline.ops(
                    "geometry.depth_normals@1",
                    sample["prior_depth"].squeeze(-1),
                    sample["camera"].K,
                )
            error = 1 - (normal * target).sum(-1)
            gate = (
                geometry.ambiguity_mask.squeeze(-1).detach()
                * valid
                * target_valid
                * (sample["mask"].squeeze(-1) > 0)
            )
            terms["ambiguity_normal"] = (
                settings.ambiguity_normal * (error * gate).mean()
            )
        return terms
