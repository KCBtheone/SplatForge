"""Renderer protocols and a tiled, differentiable paper reference.

Tile selection is a discrete eager operation with an explicit host copy of
bounds. Numerical operators and their gradients stay on the model device.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol

import torch
import torch.nn.functional as F

from ..gaussian import SurfaceOperators
from ..providers.torch.gaussian.reference import rotation_matrix
from .cameras import Camera
from .plugins import ComponentRegistry


@dataclass
class GaussianView:
    means: torch.Tensor
    quats: torch.Tensor
    scales: torch.Tensor
    opacities: torch.Tensor
    sh: torch.Tensor
    sh_degree: int

    @classmethod
    def from_model(cls, model):
        return cls(
            model.means,
            model.quats,
            model.scales,
            model.opacities,
            model.sh,
            int(model.active_sh_degree),
        )

    def isolated_geometry(self, selected):
        def isolate(tensor):
            shape = (len(selected),) + (1,) * (tensor.ndim - 1)
            return torch.where(selected.reshape(shape), tensor, tensor.detach())

        return GaussianView(
            isolate(self.means),
            isolate(self.quats),
            self.scales.detach(),
            self.opacities.detach(),
            self.sh.detach(),
            self.sh_degree,
        )


@dataclass
class RenderOutput:
    rgb: torch.Tensor
    alpha: torch.Tensor
    depth: torch.Tensor
    normals: torch.Tensor
    distortion_l1: torch.Tensor | None
    distortion_l2: torch.Tensor
    median_depth: torch.Tensor
    ray_color: torch.Tensor
    ambiguity_mask: torch.Tensor
    projected_means: torch.Tensor | None = None
    projected_radii: torch.Tensor | None = None
    normal_numerator: torch.Tensor | None = None
    distortion_profile: str = "both"
    camera: Camera | None = None
    gaussian_rows: torch.Tensor | None = None
    isolated_depth: torch.Tensor | None = None
    plane_distance: torch.Tensor | None = None
    observed: torch.Tensor | None = None

    def bind_inputs(self, camera: Camera, gaussian_rows: torch.Tensor) -> RenderOutput:
        if self.camera is not None and self.camera is not camera:
            raise ValueError("render output belongs to a different pixel grid")
        if self.gaussian_rows is not None and self.gaussian_rows is not gaussian_rows:
            raise ValueError("render output belongs to a different Gaussian layout")
        self.camera = camera
        self.gaussian_rows = gaussian_rows
        return self


@dataclass(frozen=True)
class RenderRequest:
    """Maps on the supplied Camera grid and the outputs used in backward."""

    maps: tuple[tuple[str, int], ...]
    differentiable: tuple[str, ...]

    def validate(self, result: RenderOutput, camera: Camera) -> None:
        if result.camera is not camera:
            raise ValueError("render output belongs to a different pixel grid")
        for name, channels in self.maps:
            value = getattr(result, name)
            if value is None or value.shape != (camera.height, camera.width, channels):
                raise ValueError(f"renderer must provide {name} on the requested pixel grid")
            if torch.is_grad_enabled() and name in self.differentiable and not value.requires_grad:
                raise RuntimeError(f"renderer output {name} must support backward")


class Renderer(Protocol):
    def render(self, scene: GaussianView, camera, *, selected=None) -> RenderOutput: ...


def project_geometry(scene, camera, ops, eps2d, near=0.01, *, ambisur_dtu=False):
    rotation = camera.world_to_camera[:3, :3]
    means = scene.means @ rotation.T + camera.world_to_camera[:3, 3]
    x, y, z = means.unbind(-1)
    # Culled centers must not create enormous/rank-deficient Jacobians.
    # Their arithmetic still appears in a batched backward with zero adjoints;
    # 0*Inf would otherwise poison gradients of entirely invisible Gaussians.
    active = z > near
    safe = torch.where(active, z, torch.ones_like(z))
    x = torch.where(active, x, torch.zeros_like(x))
    y = torch.where(active, y, torch.zeros_like(y))
    zero = torch.zeros_like(z)
    fx, fy = camera.K[0, 0], camera.K[1, 1]
    means2d = torch.stack(
        (fx * x / safe + camera.K[0, 2], fy * y / safe + camera.K[1, 2]), -1
    )
    if ambisur_dtu:
        # Only bound the Jacobian. The projected center can lie off screen.
        limit_x = safe * (1.3 * (camera.width / 2) / fx)
        limit_y = safe * (1.3 * (camera.height / 2) / fy)
        x, y = x.clamp(-limit_x, limit_x), y.clamp(-limit_y, limit_y)
    jacobian = torch.stack(
        (
            fx / safe,
            zero,
            -fx * x / safe.square(),
            zero,
            fy / safe,
            -fy * y / safe.square(),
        ),
        -1,
    ).reshape(-1, 2, 3)
    if ambisur_dtu:
        from ..providers.torch.gaussian.ambisur_covariance import project_covariance
        cov, cov_camera, screen_cov = project_covariance(
            scene.quats, scene.scales, rotation, jacobian, ops
        )
    else:
        cov = ops("gaussian.covariance@1", scene.quats, scene.scales)
        cov_camera = rotation @ cov @ rotation.T
        screen_cov = jacobian @ cov_camera @ jacobian.transpose(-1, -2)
    filtered = screen_cov + torch.eye(2, device=means.device, dtype=means.dtype) * eps2d
    return means, cov, cov_camera, jacobian, means2d, screen_cov, filtered


def gof_screen_support(projected_axes, eps2d):
    horizontal, vertical = projected_axes.unbind(1)
    # Cauchy-Binet: the determinant of the projected covariance is the
    # squared area spanned by its axis rows, even for a thin tilted ellipse.
    raw = torch.linalg.cross(horizontal, vertical).square().sum(-1)
    trace = projected_axes.square().sum(dim=(1, 2))
    det = raw + eps2d * (trace + eps2d)
    mid = 0.5 * trace + eps2d
    largest = mid + (mid.square() - det).clamp_min(0.1).sqrt()
    radii = (3 * largest.clamp_min(0).sqrt()).ceil()
    factor = (raw.clamp_min(1e-6) / (det.clamp_min(1e-6) + 1e-6) + 1e-6).sqrt()
    return radii, torch.where((det > 1e-6) & (raw > 1e-6), factor, 0.0)


class TorchRenderer:
    def __init__(self, config, *, mode, trunc_sigma=2.0, ops=None):
        self.config = config
        self.mode = mode
        self.trunc_sigma = trunc_sigma
        self.ops = ops or SurfaceOperators()

    @property
    def provides_rade_normal_numerator(self):
        return self.mode == "radegs"

    def render(self, scene, camera, *, selected=None):
        config = self.config
        ops = self.ops
        input_camera = camera
        author_gof = self.mode == "gof" and config.backend == "gof-rays"
        if author_gof:
            from .vcr_renderer import centred_intrinsic

            camera = replace(camera, K=centred_intrinsic(camera).to(camera.K))
        means, cov, cov_camera, J, means2d, screen_cov, filtered = project_geometry(
            scene, camera, ops, config.eps2d, config.near
        )
        if means2d.requires_grad:
            means2d.retain_grad()
            means2d.absgrad = torch.zeros_like(means2d)
        inverse_screen = None if author_gof else torch.linalg.inv(filtered)
        extent = self.trunc_sigma if self.mode == "ambisur" else config.sigma_extent
        radii = extent * torch.linalg.eigvalsh(filtered)[:, -1].clamp_min(0).sqrt()
        opacity = scene.opacities
        if author_gof:
            basis = camera.world_to_camera[:3, :3] @ rotation_matrix(scene.quats)
            projected_axes = (J @ basis) * scene.scales[:, None, :]
            radii, factor = gof_screen_support(projected_axes, config.eps2d)
            opacity = opacity * factor
        elif config.antialiased:
            opacity = (
                opacity
                * (
                    torch.linalg.det(screen_cov).clamp_min(0)
                    / torch.linalg.det(filtered).clamp_min(1e-12)
                ).sqrt()
            )
        colors = ops(
            "gaussian.sh_color@1",
            scene.sh,
            scene.means - camera.origin,
            degree=scene.sh_degree,
        )
        ray_colors = (
            ops(
                "gaussian.sh_color@1",
                scene.sh,
                scene.means.detach() - camera.origin,
                degree=scene.sh_degree,
            )
            if self.mode == "ambisur"
            else colors
        )
        rays = ops(
            "camera.pixel_rays@1", camera.K, width=camera.width, height=camera.height
        )
        if self.mode == "radegs":
            radial = F.normalize(means, dim=-1)
            fullJ = torch.cat((J, radial[:, None, :]), 1)
            transformed = fullJ @ cov_camera @ fullJ.transpose(-1, -2)
            # Conditional mean of radial distance in locally affine ray space.
            gain = (
                transformed[:, 2:3, :2] @ torch.linalg.inv(transformed[:, :2, :2])
            ).squeeze(1)
            ray_normal = torch.cat((gain, -torch.ones_like(gain[:, :1])), 1)
            gaussian_normals = F.normalize(
                (fullJ.transpose(-1, -2) @ ray_normal.unsqueeze(-1)).squeeze(-1), dim=-1
            )
        elif self.mode in ("ambisur", "ewa", "scaffold"):
            rotation = rotation_matrix(scene.quats)
            axis = scene.scales.detach().argmin(-1)
            world_normal = rotation.gather(
                2, axis[:, None, None].expand(-1, 3, 1)
            ).squeeze(-1)
            gaussian_normals = world_normal @ camera.world_to_camera[:3, :3].T
            gaussian_normals = torch.where(
                (gaussian_normals * means).sum(-1, keepdim=True) > 0,
                -gaussian_normals,
                gaussian_normals,
            )
            if self.mode == "ambisur":
                plane_distance = (gaussian_normals * means).sum(-1)
        elif self.mode == "gof":
            if author_gof:
                # Cycle the principal axes so the thinnest one comes last.
                thin = scene.scales.detach().argmin(-1, keepdim=True)
                order = (thin + thin.new_tensor([1, 2, 0])) % 3
                basis = basis.gather(2, order[:, None].expand(-1, 3, -1))
                # Inverse ray covariance includes the GOF variance floor.
                # Keep the projection, opacity filter and mesh seed size intact.
                ray_scales = (scene.scales.square() + 1.e-7).sqrt()
                sx, sy, sz = ray_scales.gather(1, order).unbind(-1)
                axis_weights = torch.stack(((sz / sx).square(), (sz / sy).square(),
                                            torch.ones_like(sz)), dim=-1)
                area_weights = torch.stack((sy.reciprocal(), sx.reciprocal(),
                                            (sz / sx) / sy), dim=-1)
                precise_slot = None
                if scene.quats.dtype == torch.float32:
                    # The transverse opacity gradient amplifies orientation
                    # roundoff by the squared aspect ratio. Preserve the thin
                    # projection once that amplification reaches 1 / eps.
                    threshold = torch.finfo(torch.float32).eps ** 0.5
                    widest = torch.maximum(sx.detach(), sy.detach())
                    narrow_ids = (sz.detach() < threshold * widest).nonzero().flatten()
                    if len(narrow_ids):
                        precise_slot = torch.full_like(thin[:, 0], -1)
                        precise_slot[narrow_ids] = torch.arange(
                            len(narrow_ids), device=thin.device
                        )
                        precise_basis = camera.world_to_camera[:3, :3].double() @ rotation_matrix(
                            scene.quats[narrow_ids].double()
                        )
                        precise_basis = precise_basis.gather(
                            2, order[narrow_ids, None].expand(-1, 3, -1)
                        )
            else:
                inverse_cov = torch.linalg.inv(cov_camera)
            # An exact project/unproject composition exposes view-space means
            # for densification without replacing the ray-Gaussian geometry.
            proxy_xy = (
                (means2d - camera.K[:2, 2])
                * means[:, 2:3]
                / torch.stack((camera.K[0, 0], camera.K[1, 1]))
            )
            proxy_means = torch.cat((proxy_xy, means[:, 2:3]), -1)
        else:
            raise ValueError(f"unsupported Torch rendering semantics: {self.mode}")
        bounds = (
            torch.cat(
                (means2d.detach(), radii.detach()[:, None], means.detach()[:, 2:3]), 1
            )
            .cpu()
            .numpy()
        )
        tile = 16 if author_gof else config.tile_size
        images = {
            name: []
            for name in (
                "rgb",
                "alpha",
                "depth",
                "normals",
                "distortion_l1",
                "distortion_l2",
                "median_depth",
                "ray_color",
                "ambiguity_mask",
            )
        }
        if self.mode in ("gof", "radegs", "scaffold"):
            images["normal_numerator"] = []
        for top in range(0, camera.height, tile):
            row = {name: [] for name in images}
            height = min(tile, camera.height - top)
            for left in range(0, camera.width, tile):
                width = min(tile, camera.width - left)
                visible = (
                    (bounds[:, 0] + bounds[:, 2] >= left)
                    & (bounds[:, 0] - bounds[:, 2] <= left + width)
                    & (bounds[:, 1] + bounds[:, 2] >= top)
                    & (bounds[:, 1] - bounds[:, 2] <= top + height)
                    & (bounds[:, 3] > config.near)
                    & (bounds[:, 3] < config.far)
                )
                if author_gof:
                    # CUDA bins the EWA radius around integer pixel centers.
                    anchor = bounds[:, :2] - 0.5
                    lower = (anchor - bounds[:, 2:3]) / tile
                    upper = (anchor + bounds[:, 2:3] + tile - 1) / tile
                    visible = (
                        (lower[:, 0].astype(int) <= left // tile)
                        & (upper[:, 0].astype(int) > left // tile)
                        & (lower[:, 1].astype(int) <= top // tile)
                        & (upper[:, 1].astype(int) > top // tile)
                        & (bounds[:, 3] > 0.2)
                    )
                indices = torch.as_tensor(
                    visible.nonzero()[0], device=scene.means.device, dtype=torch.long
                )
                indices = indices[means[indices, 2].argsort(stable=True)]
                tile_rays = rays[top : top + height, left : left + width].reshape(-1, 3)
                pixels = (tile_rays @ camera.K.T)[:, :2]
                delta = pixels.unsqueeze(0) - means2d[indices, None]
                if not author_gof:
                    squared = torch.einsum(
                        "npi,nij,npj->np", delta, inverse_screen[indices], delta
                    )
                if self.mode == "gof":
                    pixel_means = proxy_means[indices, None, :].expand(
                        -1, len(tile_rays), -1
                    )
                    if pixel_means.requires_grad:
                        z = means[indices, 2].detach()
                        focal = torch.stack((camera.K[0, 0], camera.K[1, 1]))

                        def accumulate(gradient, ids=indices, depths=z, target=means2d):
                            value = (
                                (gradient[..., :2] * depths[:, None, None] / focal)
                                .abs()
                                .sum(1)
                            )
                            target.absgrad.index_add_(0, ids, value)

                        pixel_means.register_hook(accumulate)
                    if author_gof:
                        axes = basis[indices]
                        local_ray = torch.einsum("pi,nij->npj", tile_rays, axes)
                        local_mean = torch.einsum("npi,nij->npj", pixel_means, axes)
                        if precise_slot is not None:
                            slots = precise_slot[indices]
                            narrow = (slots >= 0).nonzero().flatten()
                            if len(narrow):
                                frames = precise_basis[slots[narrow]]
                                narrow_rays = torch.einsum(
                                    "pi,nij->npj", tile_rays.double(), frames
                                )
                                narrow_means = torch.einsum(
                                    "npi,nij->npj", pixel_means[narrow].double(), frames
                                )
                                local_ray = local_ray.index_copy(0, narrow, narrow_rays.to(local_ray))
                                local_mean = local_mean.index_copy(0, narrow, narrow_means.to(local_mean))
                        weighted_ray = local_ray * axis_weights[indices, None]
                        denominator = (local_ray * weighted_ray).sum(-1)
                        depth = (local_mean * weighted_ray).sum(-1) / denominator
                        # Divide both ray quadratics by the largest precision
                        # before evaluation. The cross product gives the
                        # squared perpendicular distance without subtraction.
                        area = torch.linalg.cross(local_mean, local_ray) * area_weights[indices, None]
                        exponent = area.square().sum(-1) / denominator
                        unit_scale = weighted_ray.abs().amax(-1, keepdim=True).detach()
                        qd = torch.einsum("nij,npj->npi", axes, weighted_ray / unit_scale)
                    else:
                        qd = torch.einsum("nij,pj->npi", inverse_cov[indices], tile_rays)
                        denominator = (qd * tile_rays).sum(-1).clamp_min(1e-12)
                        depth = (pixel_means * qd).sum(-1) / denominator
                        offset = depth[..., None] * tile_rays - pixel_means
                        exponent = torch.einsum(
                            "npi,nij,npj->np", offset, inverse_cov[indices], offset
                        )
                    response = torch.exp(-0.5 * exponent.clamp_min(0))
                    normals = F.normalize(-qd, dim=-1)
                else:
                    if delta.requires_grad:

                        def accumulate(gradient, ids=indices, target=means2d):
                            target.absgrad.index_add_(0, ids, gradient.abs().sum(1))

                        delta.register_hook(accumulate)
                    response = torch.exp(-0.5 * squared)
                    normals = gaussian_normals[indices, None, :].expand(
                        -1, len(tile_rays), -1
                    )
                    if self.mode == "radegs":
                        radial_depth = torch.linalg.vector_norm(means[indices], dim=-1)[
                            :, None
                        ] + (gain[indices, None] * delta).sum(-1)
                        depth = radial_depth / torch.linalg.vector_norm(
                            tile_rays, dim=-1
                        )
                    elif self.mode == "ewa":
                        depth = means[indices, 2:3].expand_as(response)
                    elif self.mode == "scaffold":
                        radial = means[indices].norm(dim=-1, keepdim=True)
                        depth = radial / tile_rays.norm(dim=-1)
                    else:
                        denominator = (normals * tile_rays).sum(-1)
                        safe = torch.where(
                            denominator.abs() > 1e-8,
                            denominator,
                            torch.ones_like(denominator),
                        )
                        depth = plane_distance[indices, None] / safe
                        response = torch.where(denominator.abs() > 1e-8, response, 0)
                if author_gof:
                    unclamped = opacity[indices, None] * response
                    alphas = unclamped + (unclamped.clamp(max=0.99) - unclamped).detach()
                    alphas = torch.where((depth > 0.2) & (alphas >= 1 / 255), alphas, 0)
                    alphas = torch.where((1 - alphas).cumprod(0) >= 1e-4, alphas, 0)
                else:
                    response = torch.where(
                        (squared <= extent**2) & (depth > config.near) & (depth < config.far),
                        response, 0,
                    )
                    alphas = opacity[indices, None] * response
                rgb, alpha, znum, nnum, l1, l2, median, weights = ops(
                    "splat.alpha_composite@1", alphas, colors[indices], depth, normals,
                    detach_l1_weights=self.mode == "gof",
                )
                expected = znum / alpha.clamp_min(1e-8)
                if author_gof:
                    from .methods.gof import gof_depth_statistics

                    median, l2 = gof_depth_statistics(weights, depth)
                    expected = median
                if self.mode == "ambisur":
                    dnum = (weights * plane_distance[indices, None]).sum(0)
                    denominator = (nnum * tile_rays).sum(-1)
                    expected = torch.where(
                        denominator.abs() > 1e-8,
                        dnum
                        / torch.where(
                            denominator.abs() > 1e-8,
                            denominator,
                            torch.ones_like(denominator),
                        ),
                        0,
                    )
                expected = torch.where(alpha > 1e-8, expected, 0)
                ray_color = (
                    ops(
                        "gaussian.ray_color_variance@1",
                        weights,
                        ray_colors[indices],
                        rgb,
                    )
                    if self.mode == "ambisur"
                    else torch.zeros_like(alpha)
                )
                ambiguity = (
                    (weights * selected[indices, None].to(weights.dtype)).sum(0)
                    if selected is not None
                    else torch.zeros_like(alpha)
                )
                background = rgb.new_tensor(config.background)
                values = {
                    "rgb": rgb + (1 - alpha[:, None]) * background,
                    "alpha": alpha[:, None],
                    "depth": expected[:, None],
                    "normals": F.normalize(nnum, dim=-1),
                    "distortion_l1": l1[:, None],
                    "distortion_l2": l2[:, None],
                    "median_depth": median[:, None],
                    "ray_color": ray_color[:, None],
                    "ambiguity_mask": ambiguity[:, None],
                }
                if self.mode in ("gof", "radegs", "scaffold"):
                    values["normal_numerator"] = nnum
                for name, value in values.items():
                    row[name].append(value.reshape(height, width, -1))
            for name in row:
                images[name].append(torch.cat(row[name], 1))
        return RenderOutput(
            **{name: torch.cat(value, 0) for name, value in images.items()},
            projected_means=means2d,
            projected_radii=radii,
            camera=input_camera,
            gaussian_rows=scene.means,
        )


renderers = ComponentRegistry("splatforge.renderers")
renderers.register("torch", TorchRenderer)


def _gof_renderer(config, **kwargs):
    if kwargs["mode"] != "gof":
        raise ValueError("gof-rays requires the GOF method")
    return TorchRenderer(config, **kwargs)


renderers.register("gof-rays", _gof_renderer)


def _gof_dtu_factory(config, **kwargs):
    from ..providers.torch.gaussian.gof_raster import GOFRaster

    return GOFRaster(config, **kwargs)


renderers.register("cuda-gof-dtu", _gof_dtu_factory)


def _milo_factory(config, **kwargs):
    from ..providers.torch.gaussian.milo_splat import MiloSplat

    return MiloSplat(config, **kwargs)


renderers.register("cuda-milo", _milo_factory)


def _bound_ewa(config, **kwargs):
    from ..providers.torch.gaussian.bound_ewa import BoundEWA

    return BoundEWA(config, **kwargs)


renderers.register("bound-ewa", _bound_ewa)


def _surface_rays(config, **kwargs):
    from .methods.surface_rays import SurfaceRayRenderer
    return SurfaceRayRenderer(config, **kwargs)


renderers.register("surface-rays", _surface_rays)


def _batched_factory(config, **kwargs):
    from .batched_renderer import BatchedTorchRenderer

    return BatchedTorchRenderer(config, **kwargs)


renderers.register("torch-batched", _batched_factory)


def _ambisur_center_layout_factory(config, **kwargs):
    from .ambisur_events import CenterLayoutEvents

    if kwargs.get("mode") != "ambisur":
        raise ValueError("center-layout event backend implements AmbiSuR only")
    renderer = _batched_factory(config, **kwargs)
    renderer.ambisur_event_producer = CenterLayoutEvents()
    return renderer


renderers.register("torch-batched-ambisur", _ambisur_center_layout_factory)


def _ambisur_shared_factory(config, **kwargs):
    from .ambisur_recipe import AmbiSuRDTURenderer
    return AmbiSuRDTURenderer(config, **kwargs)


renderers.register("cuda-ambisur-shared", _ambisur_shared_factory)


def _ambisur_aten_factory(config, **kwargs):
    from .ambisur_aten import AtenCenterLayoutEvents, AtenCompositeOperators

    renderer = _ambisur_center_layout_factory(config, **kwargs)
    renderer.ambisur_event_producer = AtenCenterLayoutEvents()
    renderer.ops = AtenCompositeOperators(renderer.ops)
    return renderer


renderers.register("torch-batched-ambisur-aten", _ambisur_aten_factory)


def _cuda_composite_factory(config, **kwargs):
    from ..gaussian.ops import create_surface_runtime
    from ..providers.torch.gaussian.cuda_composite import implementation

    candidate, capability = implementation()
    runtime = create_surface_runtime(
        implementations=[candidate], capabilities=[capability]
    )
    kwargs["ops"] = SurfaceOperators(
        runtime,
        implementations={
            "splat.alpha_composite@3": candidate.manifest.implementation_id
        },
    )
    return _batched_factory(config, **kwargs)


renderers.register("torch-batched-cuda-composite", _cuda_composite_factory)


def _cuda_binned_composite_factory(config, **kwargs):
    renderer = _cuda_composite_factory(config, **kwargs)
    renderer.cuda_binning = True
    return renderer


renderers.register("cuda-binned-torch-composite", _cuda_binned_composite_factory)


def _cuda_binned_events_factory(config, **kwargs):
    if kwargs.get("mode") not in ("gof", "ambisur"):
        raise ValueError("fused event backend implements GOF and AmbiSuR only")
    renderer = _cuda_binned_composite_factory(config, **kwargs)
    renderer.cuda_events = True
    return renderer


renderers.register("cuda-binned-events-composite", _cuda_binned_events_factory)


def _compiled_factory(config, **kwargs):
    from .batched_renderer import BatchedTorchRenderer

    return BatchedTorchRenderer(config, compiled=True, **kwargs)


renderers.register("torch-compiled", _compiled_factory)


def _native_radegs_tile_factory(config, **kwargs):
    if kwargs.get('mode') != 'radegs':
        raise ValueError('native tile implements the declared RaDe-GS equations only')
    from ..providers.torch.gaussian.radegs_tile_cuda import render_tile
    renderer = _batched_factory(config, **kwargs)
    renderer.native_radegs_tile = render_tile
    return renderer


renderers.register('torch-native-radegs-tile', _native_radegs_tile_factory)


def _live_support_radegs_factory(config, **kwargs):
    if kwargs.get('mode') != 'radegs':
        raise ValueError('live support native tile requires declared RaDe-GS equations')
    from ..providers.torch.gaussian.radegs_tile_cuda import render_live_support_tile
    renderer = _batched_factory(config, **kwargs)
    renderer.native_radegs_tile = render_live_support_tile
    return renderer


renderers.register('torch-native-radegs-live-support', _live_support_radegs_factory)


def _original_primal_native_factory(config, **kwargs):
    if kwargs.get('mode') != 'radegs':
        raise ValueError('original primal/native pullback requires declared RaDe-GS equations')
    from ..providers.torch.gaussian.radegs_tile_cuda import render_original_primal_native_pullback
    renderer = _batched_factory(config, **kwargs)
    renderer.native_primal_pullback = render_original_primal_native_pullback
    return renderer


renderers.register('torch-original-primal-native-pullback', _original_primal_native_factory)


def _gsplat_rade_factory(config, *, mode, trunc_sigma, ops):
    from ..integrations.gsplat_radegs import GsplatRadeRenderer

    if mode != "radegs":
        raise ValueError(
            "gsplat-radegs implements RaDe-GS, not AmbiSuR/GOF; select the corresponding explicit backend"
        )
    return GsplatRadeRenderer(config, ops=ops)


renderers.register("gsplat-radegs", _gsplat_rade_factory)


def _gsplat_rade_moment_factory(config, *, mode, trunc_sigma, ops):
    from ..integrations.gsplat_radegs_moments import GsplatRadeMomentRenderer

    if mode != "radegs":
        raise ValueError("native RaDe-GS moment backend only supports RaDe-GS")
    return GsplatRadeMomentRenderer(
        config, ops=ops, exact_basis_geometry=True, centered_l2=True, depth_xy_bridge=True,
        ordered_adjoint_build_directory=getattr(config, "ordered_adjoint_build_directory", ""),
        replay_transmittance=getattr(config, "replay_transmittance", False),
    )


renderers.register("gsplat-radegs-moments", _gsplat_rade_moment_factory)


def _gsplat_rade_stable_factory(config, *, mode, trunc_sigma, ops):
    from ..integrations.gsplat_radegs_moments import GsplatRadeMomentRenderer

    if mode != "radegs":
        raise ValueError("stable native moment backend only supports RaDe-GS")
    return GsplatRadeMomentRenderer(config, ops=ops, stable_geometry=True)


renderers.register("gsplat-radegs-stable-moments", _gsplat_rade_stable_factory)


def _radegs_dtu(config, *, mode, trunc_sigma, ops):
    from ..integrations.gsplat_radegs_moments import GsplatRadeMomentRenderer
    from gsplat.cuda._wrapper import spherical_harmonics

    if mode != "radegs":
        raise ValueError("gsplat-radegs-dtu requires the RaDe-GS method")

    def operators(name, *args, **kwargs):
        if name == "gaussian.sh_color@1":
            coeff, direction = args
            return (spherical_harmonics(kwargs["degree"], direction, coeff) + .5).clamp_min(0.)
        return ops(name, *args, **kwargs)

    return GsplatRadeMomentRenderer(config, ops=operators, stable_geometry=True,
                                    cuda_geometry=True, depth_xy_bridge=True)


renderers.register("gsplat-radegs-dtu", _radegs_dtu)


def _gsplat_rade_cuda_stable_factory(config, *, mode, trunc_sigma, ops):
    from ..integrations.gsplat_radegs_moments import GsplatRadeMomentRenderer

    if mode != "radegs":
        raise ValueError("fused stable RaDe-GS geometry only supports RaDe-GS")
    return GsplatRadeMomentRenderer(
        config, ops=ops, stable_geometry=True, cuda_geometry=True
    )


renderers.register(
    "gsplat-radegs-cuda-stable-moments", _gsplat_rade_cuda_stable_factory
)


def _vcr_native_factory(config, **kwargs):
    from .vcr_renderer import VCRNativeRenderer

    return VCRNativeRenderer(config, **kwargs)


renderers.register("vcr-native", _vcr_native_factory)


def make_renderer(config, method, ops):
    return renderers.get(config.backend)(
        config,
        mode=method.rendering_mode,
        trunc_sigma=method.config.loss.trunc_sigma,
        ops=ops,
    )


def bind_configured_ordered_adjoint(renderer):
    """Activate the configured owned ordered adjoint without a fallback."""
    if getattr(renderer, "ordered_adjoint_build_directory", ""):
        renderer.bind_ordered_adjoint()
    return renderer
