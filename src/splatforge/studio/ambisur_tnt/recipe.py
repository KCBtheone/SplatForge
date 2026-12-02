"""Effective TNT training and extraction settings."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from math import isfinite


@dataclass(frozen=True)
class Recipe:
    iterations: int = 30_000
    resolution: int = 2
    ncc_scale: float = 0.5
    seed: int = 0
    trunc_sigma: float = 2.0
    position_lr_start: float = 0.00016
    position_lr_end: float = 0.0000016
    position_lr_steps: int = 30_000
    sh_lr: float = 0.0025
    opacity_lr: float = 0.05
    scale_lr: float = 0.005
    rotation_lr: float = 0.001
    exposure: bool = True
    white_background: bool = False
    ssim_weight: float = 0.2
    scale_weight: float = 100.0
    depth_from: int = 1000
    depth_weight: float = 0.1
    depth_confidence_quantile: float = 0.0
    geometry_from: int = 7000
    normal_weight: float = 0.015
    reprojection_weight: float = 0.03
    ncc_weight: float = 0.15
    neighbor_count: int = 8
    neighbor_max_angle: float = 30.0
    neighbor_min_distance: float = 0.01
    neighbor_max_distance: float = 1.5
    reprojection_cutoff: float = 1.0
    patch_radius: int = 3
    patch_samples: int = 102_400
    dense_patch_interval: int = 200
    sh_from: int = 7000
    sh_weight: float = 0.1
    sh_decay: float = 0.01
    sh_low_quantile: float = 0.02
    sh_low_cap: float = 1.0
    sh_high_quantile: float = 0.95
    ray_from: int = 5000
    ray_weight: float = 1e-5
    densify_from: int = 500
    densify_until: int = 15_000
    densify_interval: int = 100
    trim_interval: int = 1000
    opacity_reset: int = 3000
    opacity_cull: float = 0.05
    grad_threshold: float = 0.0002
    abs_grad_threshold: float = 0.00015
    min_abs_split_radius: float = 20.0
    max_abs_splits: int = 50_000
    max_points: int = 6_000_000
    dense_fraction: float = 0.001
    tsdf_truncation: float = 4.0
    clusters: int = 1
    cluster_start: int = 1
    voxel_size: float = 0.002
    voxel_resolution: int = 2048
    mesh_far: float = 20.0
    grazing_angle: float = 80.0
    max_height: float = 200.0


SCENE_SETTINGS = {
    "default": {},
    "Barn": {"max_abs_splits": 100_000},
    "Caterpillar": {"sh_weight": 0.0, "tsdf_truncation": 1.0, "clusters": 2},
    "Church": {},
    "Courthouse": {"sh_weight": 0.0, "max_height": 1.7},
    "Ignatius": {},
    "Meetingroom": {"sh_low_quantile": 0.20, "sh_decay": 1.0},
    "Truck": {"tsdf_truncation": 1.0, "clusters": 2},
}


def scene_recipe(scene: str, overrides: dict | None = None) -> Recipe:
    recipe = replace(Recipe(), **SCENE_SETTINGS[scene])
    defaults = asdict(Recipe())
    settings = overrides or {}
    for key, value in settings.items():
        if key not in defaults:
            raise ValueError(f"Unknown TNT recipe setting {key!r}")
        expected = type(defaults[key])
        if expected is float:
            if type(value) not in (float, int) or not isfinite(value):
                raise ValueError(f"TNT recipe setting {key} must be a finite number")
        elif type(value) is not expected:
            raise ValueError(f"TNT recipe setting {key} must be {expected.__name__}")
    recipe = replace(recipe, **settings)
    positive = (recipe.iterations, recipe.resolution, recipe.position_lr_steps, recipe.position_lr_start,
                recipe.position_lr_end, recipe.ncc_scale, recipe.trunc_sigma, recipe.densify_interval,
                recipe.opacity_reset, recipe.patch_samples, recipe.voxel_size, recipe.voxel_resolution,
                recipe.tsdf_truncation)
    if min(positive) <= 0:
        raise ValueError("Resolution, schedule lengths, sample counts, learning rates and voxel sizes must be positive.")
    if not 0 < recipe.mesh_far <= 65.535 or not 0 < recipe.grazing_angle <= 90:
        raise ValueError("Mesh depth must fit millimeter encoding and the grazing angle must be within (0, 90].")
    if not 0 <= recipe.sh_low_quantile <= recipe.sh_high_quantile <= 1:
        raise ValueError("SH quantiles must be ordered within [0, 1].")
    if not 0 <= recipe.depth_confidence_quantile <= 1:
        raise ValueError("The depth confidence quantile must be within [0, 1].")
    if not 1 <= recipe.cluster_start <= recipe.clusters:
        raise ValueError("The first TSDF cluster must be within the selected range.")
    return recipe
