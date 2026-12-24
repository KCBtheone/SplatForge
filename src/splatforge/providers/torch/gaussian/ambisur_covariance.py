"""Fixed-camera AmbiSuR covariance projection with a row-wise FP32 adjoint."""

from functools import lru_cache
import os
from pathlib import Path

import torch

from .reference import rotation_matrix


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load
    from ...._paths import output_path

    build = output_path(Path(os.environ["TORCH_EXTENSIONS_DIR"]) / "ambisur_covariance")
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="sf_ambisur_covariance",
        sources=[str(Path(__file__).with_suffix(".cu"))],
        build_directory=str(build),
        extra_cuda_cflags=["-O3"],
        verbose=False,
    )


class _ProjectedCovariance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, covariance, axes, weighted, rotation, jacobian):
        camera = rotation @ covariance @ rotation.T
        left = jacobian @ camera
        screen = left @ jacobian.transpose(-1, -2)
        ctx.save_for_backward(axes, weighted, rotation, jacobian, camera, left)
        return covariance, camera, screen

    @staticmethod
    def backward(ctx, world_grad, camera_grad, screen_grad):
        inputs = (*ctx.saved_tensors, world_grad, camera_grad, screen_grad)
        axes_grad, weighted_grad, jacobian_grad = extension().adjoint(
            *(a.contiguous() for a in inputs)
        )
        return None, axes_grad, weighted_grad, None, jacobian_grad


def project_covariance(quats, scales, rotation, jacobian, ops):
    if not quats.is_cuda or rotation.requires_grad:
        raise ValueError("AmbiSuR covariance adjoint requires CUDA and a fixed camera")
    if "gaussian.covariance@1" in ops.implementations:
        raise ValueError("AmbiSuR covariance adjoint requires the standard Torch covariance")
    # Keep the exact registered forward. Its two factors carry the pullback to
    # the same rotation and scale expressions outside the custom function.
    with torch.no_grad():
        covariance = ops("gaussian.covariance@1", quats, scales)
    axes = rotation_matrix(quats)
    weighted = axes * scales.square().unsqueeze(-2)
    return _ProjectedCovariance.apply(covariance, axes, weighted, rotation, jacobian)
