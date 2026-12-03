"""Camera sampling widths for the GOF, SOF and GGGS training profiles."""

import math
import torch

from ...integrations.radegs_filter3d import convolve_fields, filtered_opacity_logit_limit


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
