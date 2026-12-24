"""Camera sampling widths for the GOF, SOF and GGGS training profiles."""

import math
import torch

from ...integrations.radegs_filter3d import convolve_fields, filtered_opacity_logit_limit
from ...providers.torch.gaussian.reference import rotation_matrix
from ..gof_recipe import DTUDensifier


class StochasticDensifier(DTUDensifier):
    """GGGS splits absolute-gradient outliers regardless of their size."""

    @torch.no_grad()
    def grow(self, model, optimizer, step):
        counts = self.observations.clamp_min(1)
        signed = self.gradient / counts >= self.config.gradient_threshold
        votes = self.absolute / counts
        exceptional = votes >= torch.quantile(votes, 1. - signed.float().mean())
        scales = model.scales
        large = scales.amax(1) > self.config.grow_scale_fraction * self.extent
        # A small splat can receive an ordinary clone before it is split.
        live = model.opacities >= self.config.prune_opacity
        divide = (large & signed) | exceptional
        keep = torch.where(live & ~divide)[0]
        clones = torch.where(live & signed & ~large)[0]
        splits = torch.where(live & divide)[0].repeat(2)
        parents = torch.cat((clones, splits))
        if not len(keep) + len(parents):
            raise FloatingPointError("GGGS density update removed the entire population")
        widths = scales[parents]
        offsets = torch.normal(torch.zeros_like(widths), widths)
        oriented = rotation_matrix(model.quats[parents]) @ offsets[..., None]
        widths[len(clones):] /= 1.6
        self._replace(model, optimizer, keep, parents,
                      child_means=model.means[parents]+oriented.squeeze(-1), child_log_scales=widths.log())
        self.absolute = torch.zeros_like(self.gradient)


@torch.no_grad()
def reset_peak(model, sigma, optimizer, method):
    logits = model.params["opacity_logits"]
    _, coefficient = convolve_fields(model.scales, torch.ones_like(logits), sigma)
    limit = filtered_opacity_logit_limit(coefficient, logits.new_tensor(.01))
    if method == "gggs":
        limit = limit.clamp_max(torch.logit(logits.new_tensor(.9999)))
    logits.clamp_(max=limit)
    moments = optimizer.state.get(logits, {})
    for name in ("exp_avg", "exp_avg_sq"):
        if name in moments:
            moments[name].zero_()


@torch.no_grad()
def training_sigma(means, cameras, method):
    distance = means.new_full((len(means),), torch.inf)
    # SOF's CUDA filter accepts one calibration for the entire camera array.
    # GGGS uses each view's footprint and divides by the global maximum fx.
    common = cameras[0]
    focal = common.K[0, 0].to(means)
    for camera in cameras:
        view = camera.world_to_camera.to(means)
        local = means @ view[:3, :3].T + view[:3, 3]
        z = local[:, 2]
        calibration = common if method == "sof" else camera
        fx, fy = calibration.K.diag()[:2].to(means)
        extent = .65 if method in ("gof", "sof") else .575
        valid = ((z > .2)
                 & (local[:, 0].abs() * fx <= z * calibration.width * extent)
                 & (local[:, 1].abs() * fy <= z * calibration.height * extent))
        distance = torch.where(valid, torch.minimum(distance, z), distance)
        focal = torch.maximum(focal, fx)
    seen = distance.isfinite()
    if method == "gof" and not seen.any():
        raise ValueError("GOF training cameras see no Gaussian centers for the 3D filter")
    farthest = torch.where(seen, distance, 0.).amax()
    sigma = torch.where(seen, distance, farthest) * (math.sqrt(.2) / focal)
    # With no visible training seed, SOF CUDA leaves all widths at its -1
    # sentinel and squares them when filtering. GGGS has no observed maximum.
    return torch.where(~seen.any(), 1. if method == "sof" else 0., sigma)
