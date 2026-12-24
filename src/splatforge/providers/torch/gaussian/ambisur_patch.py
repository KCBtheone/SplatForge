"""Differentiable 7x7 image-pair matching on fixed DTU views."""

from functools import lru_cache
import os
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def extension():
    from torch.utils.cpp_extension import load
    from ...._paths import output_path

    build = output_path(Path(os.environ["TORCH_EXTENSIONS_DIR"]) / "ambisur_patch_camera")
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="sf_ambisur_patch",
        sources=[str(Path(__file__).with_suffix(".cu"))],
        build_directory=str(build),
        extra_cuda_cflags=["-O3", "--fmad=false"],
        verbose=False,
    )


class _PlanePatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ratio, pixels, reference, neighbor, transform, k, other_k):
        inputs = (pixels, ratio, reference, neighbor, transform, k, other_k)
        costs, derivative = extension().match(*(t.contiguous() for t in inputs))
        ctx.save_for_backward(derivative)
        return costs

    @staticmethod
    def backward(ctx, grad):
        derivative, = ctx.saved_tensors
        return grad[:, None] * derivative, None, None, None, None, None, None


def fused_plane_match(pixels, normals, distances, reference, neighbor, transform, k, other_k, radius):
    if radius != 3 or not normals.is_cuda:
        raise ValueError("AmbiSuR fused patch matching requires CUDA and a 7x7 window")
    if any(t.requires_grad for t in (pixels, reference, neighbor, transform, k, other_k)):
        raise ValueError("AmbiSuR plane matching requires fixed views and pixel coordinates")
    ratio = normals / distances.clamp_min(1e-6)
    return _PlanePatch.apply(ratio, pixels, reference, neighbor, transform, k, other_k)
