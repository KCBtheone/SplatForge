"""Ray intersections and transmittance for the surface-splat recipes."""

import torch
import torch.nn.functional as F

from ...providers.torch.gaussian.reference import pixel_rays, rotation_matrix, sh_color
from ..renderers import RenderOutput


def _div(a, b):
    return a / torch.where(b.abs() > 1e-12, b, torch.ones_like(b))


def disk_footprint(center, axes, scales, intrinsics, cutoff):
    """Center and bounds of the perspective image of a tangent-plane ellipse."""
    # Homogeneous image of [u,v,1] for the local unit disc. In the
    # dual conic a tangent pixel coordinate is a double intersection.
    tangent = axes[:, :, :2] * scales[:, None, :2]
    homography = intrinsics @ torch.cat((tangent, center.unsqueeze(-1)), -1)
    metric = center.new_tensor([cutoff**2, cutoff**2, -1.0])
    dual = (homography * metric) @ homography.transpose(-1, -2)
    den = dual[:, 2, 2:3]
    midpoint = _div(dual[:, :2, 2], den)
    half_extent = (
        (midpoint.square() - _div(dual.diagonal(dim1=-2, dim2=-1)[:, :2], den))
        .clamp_min(1e-4)
        .sqrt()
    )
    radius = half_extent.amax(-1).clamp_min(cutoff * 2**-0.5).ceil()
    return midpoint, radius, den[:, 0].abs() > 1e-12


@torch.no_grad()
def quadric_bounds(center, basis, scales, focal, principal, extent):
    """Project the two cross sections of QGS's approximate support hull."""
    radii = scales[:, :2].abs().clamp_min(1e-8)
    bend = scales[:, 2:].abs() / radii.square()
    target = radii * extent
    # Positive root of 4*k*l² + 6*l = 7*target, rationalized at small bend.
    outer = torch.where(bend < 0.005, target, 14 * target / ((36 + 112 * bend * target).sqrt() + 6))
    inner = (outer - 0.5 * outer.square() / radii).clamp_min(0)
    major = radii.argmax(dim=1, keepdim=True)
    height = (bend * outer.square()).gather(1, major)
    saddle = (scales[:, 0] * scales[:, 1] < 0)[:, None]
    shape_sign = (scales[:, 0] * scales[:, 2]).sign()[:, None]
    # Saddles use the outer rectangle at both ends. At a cup's vertex
    # the inner rectangle extends slightly beyond its tangent plane.
    small = torch.where(saddle, outer, inner)
    near_z = torch.where(saddle, -height, -0.1 * shape_sign * height)
    far_z = torch.where(saddle, height, shape_sign * height)
    signs = center.new_tensor([[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]])
    extents = torch.stack((small, outer), dim=1)
    xy = extents[:, :, None] * signs
    levels = torch.stack((near_z, far_z), dim=1)[:, :, None].expand(-1, -1, 4, -1)
    corners = torch.cat((xy, levels), dim=-1).flatten(1, 2)
    camera = corners @ basis.transpose(1, 2) + center[:, None]
    projected = camera[..., :2] / camera[..., 2:].clamp_min(0.01) * focal + principal
    return projected.amin(dim=1), projected.amax(dim=1)


def quadric_intersection(origin, direction, scales, near, far, extent, *, author_kernel=False, positive=True):
    """First supported forward hit on z = kx*x^2 + ky*y^2, in local coordinates."""
    xy = origin[..., :2]
    uv = direction[..., :2]
    radii = scales[..., :2].abs().clamp_min(1e-8)
    curvature = scales[..., 2:] * scales[..., :2].sign() / radii.square()
    # QGS optimizes scale through the footprint and normal at the hit. Its
    # raster backward holds the root fixed only for the scale contribution.
    root_curvature = curvature.detach() if author_kernel else curvature
    a = (root_curvature * uv.square()).sum(-1)
    b = 2 * (root_curvature * uv * xy).sum(-1) - direction[..., 2]
    c = (root_curvature * xy.square()).sum(-1) - origin[..., 2]
    disc = b.square() - 4 * a * c
    # Stable roots also when the first hit is close to the origin.
    q = -0.5 * (b + torch.where(b >= 0, 1.0, -1.0) * disc.clamp_min(1e-20).sqrt())
    linear = a.abs() < 1e-8
    linear_hit = _div(-c, b)
    # Retain dz/da = -z²/b at the plane limit, including a = 0.
    linear_hit = linear_hit - _div(a * linear_hit.square(), b + 2 * a * linear_hit)
    first = torch.where(linear, linear_hit, _div(q, a))
    second = torch.where(linear, first, _div(c, q))
    roots = torch.stack(
        (torch.minimum(first, second), torch.maximum(first, second)), -1
    )
    in_range = torch.isfinite(roots) if author_kernel else (roots > near) & (roots < far)
    supported_roots = torch.where(in_range, roots, 0.0)
    hit = xy.unsqueeze(-2) + supported_roots.unsqueeze(-1) * uv.unsqueeze(-2)
    lengths2 = hit.square().sum(-1)
    radial_length2 = lengths2 + 1e-7 if author_kernel else lengths2.clamp_min(1e-20)
    radial = hit.square() / radial_length2.unsqueeze(-1)
    bend = (radial * curvature.unsqueeze(-2)).sum(-1)
    u = 2 * bend * radial_length2.sqrt()
    ratio = torch.where(u.abs() < 1e-3, 1 - u.square() / 6, _div(torch.asinh(u), u))
    arc_ratio = 0.5 * ((1 + u.square()).sqrt() + ratio)
    distance2 = (hit / radii.unsqueeze(-2)).square().sum(-1) * arc_ratio.square()
    good = ((disc >= 0) | linear) & (~linear | (b.abs() > 1e-12))
    if author_kernel:
        # The author's CUDA path evaluates quadratic roots even on the axis.
        good = good & (a != 0)
    valid = good.unsqueeze(-1) & in_range & (distance2 <= extent**2)
    if author_kernel:
        valid = valid & (bend != 0)
    which = (~valid[..., :1]).long()
    z = supported_roots.gather(-1, which).squeeze(-1)
    norm2 = distance2.gather(-1, which).squeeze(-1)
    p = xy + z.unsqueeze(-1) * uv
    normal = torch.cat((2 * curvature * p, -torch.ones_like(p[..., :1])), -1)
    supported = valid.any(-1)
    if author_kernel and positive:
        # Reject a negative first supported root even when its partner is positive.
        supported = supported & (z > 0)
    return z, norm2, normal, supported


def vacancy(z, peak, precision, alpha, mode):
    """Ray vacancy at z, with unit vacancy at the camera-side tail."""
    envelope = alpha * torch.exp(-0.5 * precision * (z - peak).square())
    incoming = (1 - envelope).clamp_min(1e-8)
    if mode == "sof":
        return torch.where(z < peak, incoming, 1 - alpha)
    root = incoming.sqrt()
    return torch.where(z < peak, root, (1 - alpha) / root)


def quadric_blend_order(depth, alpha, sort_depth):
    """Eight-entry QGS depth queue, including the last shared flush."""
    arrival = sort_depth.argsort(stable=True)
    by_depth = arrival[depth[:, arrival].argsort(dim=1, stable=True)]
    if len(arrival) <= 8:
        return by_depth, torch.ones_like(alpha, dtype=torch.bool)

    # A full queue emits its shallowest hit on the next arrival. Thus seven
    # prefix maxima persist and each other hit is emitted in arrival order.
    # Cascade seven prefix maxima over unique depth ranks in parallel per ray.
    ranks = by_depth.argsort(dim=1)[:, arrival]
    carry = torch.where(alpha[:, arrival] > 0, ranks, -1)
    retained = []
    for _ in range(7):
        deepest = carry.cummax(dim=1).values
        retained.append(deepest[:, -1:])
        previous = F.pad(deepest[:, :-1], (1, 0), value=-1)
        carry = torch.minimum(carry, previous)

    queue = torch.cat((carry, *reversed(retained)), dim=1)
    # The last incoming hit has no successor. Its emission and the retained
    # entries all share the CUDA scan index used by the median adjoint.
    slot = torch.arange(queue.shape[1], device=queue.device)
    index = torch.where(queue >= 0, slot, slot + queue.shape[1]).argsort(dim=1)
    index = index[:, :depth.shape[1]]
    queued_rank = queue.gather(1, index)
    ordered = by_depth.gather(1, queued_rank.clamp_min(0))
    unused = (alpha == 0).long().argmax(dim=1, keepdim=True)
    ordered = torch.where(queued_rank >= 0, ordered, unused)
    return ordered, index >= len(arrival) - 1


def conditional_gaussians(center, basis, scales, near, *, training_adjoint=False):
    """Project covariance to (x/z,y/z,radial distance) at the anchor."""
    z = center[:, 2].clamp_min(near)
    uv = center[:, :2] / z[:, None]
    ray = F.pad(uv, (0, 1), value=1.0)
    xy = torch.eye(2, device=center.device, dtype=center.dtype).expand(len(z), 2, 2)
    projection = torch.cat((xy, -uv[:, :, None]), dim=-1) / z[:, None, None]
    d = torch.cat((projection, F.normalize(ray, dim=-1)[:, None]), dim=1)
    axes = basis * scales[:, None]
    projected = d @ axes
    # Keep the triangular factor of the screen covariance. Forming and
    # inverting its normal matrix loses the minor axis of a thin tilted splat.
    horizontal, vertical, radial = projected.unbind(1)
    width = horizontal.norm(dim=-1)
    tangent = horizontal / width[:, None]
    plane_normal = torch.linalg.cross(tangent, vertical)
    height = plane_normal.norm(dim=-1)
    bitangent = torch.linalg.cross(plane_normal / height[:, None], tangent)
    shear = (vertical * tangent).sum(-1)
    footprint = torch.stack((width, shear, height), dim=-1)
    gain = torch.stack(((radial * tangent).sum(-1), (radial * bitangent).sum(-1)), dim=-1)
    local_center_ray = (d[:, 2:3] @ basis).squeeze(1)
    precision = (local_center_ray / scales).square().sum(-1)
    if training_adjoint:
        # The GGGS scale-of-ray adjoint differentiates the direction's
        # Euclidean norm, but holds its numerator direction fixed for centers.
        fixed_direction = (ray.detach()[:, None] @ basis).squeeze(1)
        precision = (fixed_direction / scales).square().sum(-1) / ray.square().sum(-1)
    normal = F.normalize(-(local_center_ray / scales.square()), dim=-1)
    return uv, footprint, gain, center.norm(dim=-1), precision, normal


def conditional_ray(ray, parameters):
    uv, footprint, gain, radius, precision, normal = parameters
    delta = ray[:, None, :2] - uv
    width, shear, height = footprint.unbind(-1)
    x = delta[..., 0] / width
    y = torch.addcmul(delta[..., 1], x, shear, value=-1) / height
    cost = x.square() + y.square()
    length = ray.norm(dim=-1, keepdim=True)
    depth = (radius + x * gain[:, 0] + y * gain[:, 1]) / length
    return cost, depth, precision * length.square(), normal.expand(len(ray), -1, -1)


def sorted_solid_depth(peak, precision, alpha, before, median, *, peak_adjoint=False):
    """SOF intersects the first solid that crosses half-opacity in peak order."""
    crosses = (before > 0.5) & (before * (1 - alpha) < 0.5)
    required = ((before - .5) / (before * alpha).clamp_min(1e-16) if peak_adjoint
                else (1 - .5 / before.clamp_min(1e-8)) / alpha.clamp_min(1e-8))
    shift = (-2 * required.clamp(1e-12, 1.0).log() / precision).clamp_min(1e-16).sqrt()
    depth = torch.where(
        crosses.any(-1, keepdim=True),
        torch.where(crosses, peak - shift, 0.0).sum(-1, keepdim=True),
        median,
    )
    if peak_adjoint:
        # SOF trains the depth channel with the selected ray peak's VJP.
        # Occupancy trains the solids at a fixed evaluation depth.
        depth = depth.detach() + (median - median.detach())
    query = depth.detach() if peak_adjoint else depth
    transmittance = vacancy(query, peak, precision, alpha, "sof")
    occupancy = 1 - transmittance.prod(-1, keepdim=True)
    if peak_adjoint:
        # The occupancy adjoint subtracts the residual measured *before*
        # processing the current contributor, using the fixed query depth.
        hit = 1 - transmittance
        prefix = F.pad(transmittance[..., :-1].cumprod(-1), (1, 0), value=1.0)
        slope = ((1 - occupancy - prefix * hit) / transmittance).detach()
        occupancy = occupancy.detach() + ((hit - hit.detach()) * slope).sum(-1, keepdim=True)
    return depth, occupancy


def surface_quantile(peak, precision, alpha, mode, near, far):
    # Bisection locates the interval. The final implicit derivative flows through
    # all Gaussian parameters, including Gaussians either side of the crossing.
    with torch.no_grad():
        width = 10 * precision.rsqrt()
        lo = (
            torch.where(alpha > 0, peak - width, far)
            .amin(-1, keepdim=True)
            .clamp(near, far)
        )
        hi = (
            torch.where(alpha > 0, peak + width, near)
            .amax(-1, keepdim=True)
            .clamp(near, far)
        )
        bracket = (
            vacancy(lo, peak, precision, alpha, mode).prod(-1, keepdim=True) >= 0.5
        ) & (vacancy(hi, peak, precision, alpha, mode).prod(-1, keepdim=True) <= 0.5)
        for _ in range(21):
            mid = (lo + hi) * 0.5
            before = (
                vacancy(mid, peak, precision, alpha, mode).prod(-1, keepdim=True) > 0.5
            )
            lo, hi = torch.where(before, mid, lo), torch.where(before, hi, mid)
        z = (lo + hi) * 0.5
    delta = z - peak
    envelope = alpha * torch.exp(-0.5 * precision * delta.square())
    deriv = envelope * precision * delta / (1 - envelope).clamp_min(1e-8)
    if mode == "gggs":
        deriv = torch.where(delta < 0, 0.5 * deriv, -0.5 * deriv)
    else:
        deriv = torch.where(delta < 0, deriv, 0.0)
    slope = deriv.sum(-1, keepdim=True).detach()
    residual = (
        vacancy(z, peak, precision, alpha, mode).log().sum(-1, keepdim=True)
        + 0.6931471805599453
    )
    crossed = bracket & (slope < -1e-8)
    return torch.where(crossed, (z - _div(residual, slope)).clamp(near, far), 0.0)


def gggs_median(ordered_peaks, precision, alpha, coarse_depth, ray_length):
    # The stochastic-solid solver searches 0.4 world units either side
    # of the coarse radial median. The rendered map records camera-z.
    half_interval = 0.4 / ray_length
    lower = (coarse_depth.detach() - half_interval).clamp_min(0.)
    upper = coarse_depth.detach() + half_interval
    median = surface_quantile(ordered_peaks, precision, alpha, "gggs", lower, upper)
    return torch.where((1 - alpha).prod(-1, keepdim=True) <= .45, median, 0.)


class SurfaceRayRenderer:
    def __init__(self, config, *, mode, **unused):
        self.config, self.mode = config, mode

    def render(self, scene, camera, *, selected=None):
        cfg, mode = self.config, self.mode
        author_quadric = mode == "qgs" and getattr(cfg, "behavior", "author") == "author"
        author_disk = mode == "2dgs" and getattr(cfg, "behavior", "author") == "author"
        author_solid = mode == "sof" and getattr(cfg, "behavior", "author") == "author"
        # A near-half incoming transmittance amplifies tiny projection errors
        # in the SOF log-root. Keep the ray geometry and prefix products in
        # double precision up to that root, with the model and outputs intact.
        if author_solid:
            camera = camera.to(scene.means.device, dtype=torch.float64)
        rotation = camera.world_to_camera[:3, :3]
        basis = rotation @ rotation_matrix(scene.quats.to(rotation))
        center = scene.means.to(rotation) @ rotation.T + camera.world_to_camera[:3, 3]
        physical_center = center
        z = center[:, 2].clamp_min(0.02 if author_quadric else cfg.near)
        focal = camera.K.diag()[:2]
        pp = camera.K[:2, 2]
        screen = center[:, :2] / z[:, None] * focal + pp
        if author_quadric:
            # Expose the same auxiliary image-space adjoint used for QGS
            # densification without modifying the physical center's gradient.
            screen = screen.detach().requires_grad_(center.requires_grad)
            dimensions = pp.new_tensor([camera.width, camera.height])
            proxy = (screen - screen.detach()) * center[:, 2:].clamp_min(0.1) * dimensions
            center = center + F.pad(proxy, (0, 1))
        elif author_disk:
            # The disk densifier reads the homography gradient accumulated
            # before backpropagating the low-pass image footprint.
            screen = screen.detach().requires_grad_(center.requires_grad)
            proxy = (screen - screen.detach()) * z[:, None] / focal
            center = center + F.pad(proxy, (0, 1))
        else:
            if screen.requires_grad:
                screen.retain_grad()
            center = torch.cat(((screen - pp) * z[:, None] / focal, center[:, 2:]), -1)
        origin = (-center[:, None, :] @ basis).squeeze(-2)
        scales = scene.scales.to(center).abs().clamp_min(1e-8)
        extent = (
            max(cfg.sigma_extent, 3.33) if mode in ("sof", "gggs") else cfg.sigma_extent
        )
        span = scales.amax(-1) * extent
        # A bounded sphere around the support, including the cap of a quadric.
        if mode == "qgs":
            span = span + scales[:, 2] * cfg.sigma_extent**2
        radii = (
            span
            * (focal.max() + (screen - pp).abs().amax(-1))
            / (z - span).clamp_min(cfg.near)
        ).clamp_min(cfg.sigma_extent * 0.7072)
        visible = (center[:, 2] + span > cfg.near) & (center[:, 2] - span < cfg.far)
        if author_quadric:
            lower, upper = quadric_bounds(center, basis, scene.signed_scales, focal, pp, cfg.sigma_extent)
            radii = ((upper - lower).amax(dim=1) / 2).ceil()
            visible = ((center[:, 2] > 0.02) & (upper > 0).all(dim=1)
                       & (lower < center.new_tensor([camera.width, camera.height])).all(dim=1))
        footprint = screen
        if mode == "2dgs":
            footprint, radii, bounded = disk_footprint(
                physical_center if author_disk else center, basis, scales, camera.K, cfg.sigma_extent
            )
            visible = (center[:, 2] > cfg.near) & bounded
            if not author_disk:
                visible = visible & (center[:, 2] < cfg.far)
        if mode == "gggs":
            conditional = conditional_gaussians(center, basis, scales, cfg.near,
                                               training_adjoint=getattr(cfg, "behavior", "author") == "author")
        colors = sh_color(scene.sh, scene.means - camera.origin.to(scene.means), degree=scene.sh_degree)
        if author_quadric:
            # Subtract the principal point before division so a pixel centered
            # on the optical axis has exactly zero lateral direction.
            fy = (torch.arange(camera.height, device=z.device, dtype=z.dtype) + 0.5 - pp[1]) / focal[1]
            fx = (torch.arange(camera.width, device=z.device, dtype=z.dtype) + 0.5 - pp[0]) / focal[0]
            y, x = torch.meshgrid(fy, fx, indexing="ij")
            rays = torch.stack((x, y, torch.ones_like(x)), dim=-1)
        else:
            rays = pixel_rays(camera.K, width=camera.width, height=camera.height)
        background = center.new_tensor(cfg.background)
        # A fully culled view contributes a zero gradient to every primitive
        # parameter, just like a view with zero compositing weight.
        inputs = (center, scene.quats, scene.scales, scene.opacities, scene.sh)
        if mode == "qgs":
            inputs += (scene.signed_scales,)
        zero_gradient = sum(value[:0].sum() for value in inputs)
        background_maps = torch.cat((background, background.new_zeros(9))) + zero_gradient
        parts = []
        tile = 16 if author_quadric else cfg.tile_size
        for top in range(0, camera.height, tile):
            row = []
            for left in range(0, camera.width, tile):
                block = rays[top : top + tile, left : left + tile]
                live = (
                    visible
                    & (footprint[:, 0] + radii >= left)
                    & (footprint[:, 0] - radii <= left + tile)
                    & (footprint[:, 1] + radii >= top)
                    & (footprint[:, 1] - radii <= top + tile)
                )
                if author_quadric:
                    live = (visible & (upper[:, 0] > left) & (lower[:, 0] < left + tile)
                            & (upper[:, 1] > top) & (lower[:, 1] < top + tile))
                ids = live.nonzero().flatten()
                flat = block.reshape(-1, 3)
                if not len(ids):
                    row.append(background_maps.expand(*block.shape[:2], 12))
                    continue
                chunks = []
                batch = max(1, cfg.tile_event_budget // len(ids))
                if author_quadric:
                    tile_depth = center[ids, 2]
                    if len(ids) > 8:
                        # The tile queue starts in order of a per-primitive ray
                        # through the projected hull midpoint clipped to the tile.
                        with torch.no_grad():
                            lo = pp.new_tensor([left, top])
                            midpoint = (lower[ids] + upper[ids]) * 0.5
                            representative = midpoint.maximum(lo).minimum(lo + tile - 1)
                            probe = F.pad((representative - pp) / focal, (0, 1), value=1.0)
                            local = torch.einsum("ni,nij->nj", probe, basis[ids])
                            z_rep, _, _, found = quadric_intersection(
                                origin[ids], local, scene.signed_scales[ids], cfg.near, cfg.far,
                                cfg.sigma_extent, author_kernel=True, positive=False,
                            )
                            tile_depth = torch.where(found, z_rep.clamp_min(0), tile_depth)
                for ray in flat.split(batch):
                    direction = torch.einsum("pi,nij->pnj", ray, basis[ids])
                    o = origin[ids]
                    s = scales[ids]
                    if mode == "qgs":
                        depth, cost, normal, valid = quadric_intersection(
                            o,
                            direction,
                            scene.signed_scales[ids],
                            cfg.near,
                            cfg.far,
                            cfg.sigma_extent,
                            author_kernel=author_quadric,
                        )
                    elif mode == "2dgs":
                        dz = direction[..., 2]
                        depth = _div(-o[:, 2], dz)
                        hit = o[:, :2] + depth[..., None] * direction[..., :2]
                        cost = (hit / s[:, :2]).square().sum(-1)
                        pixel = ray[:, :2] * focal + pp
                        lowpass = 2 * (pixel[:, None] - footprint[ids]).square().sum(-1)
                        if author_disk:
                            # In the minimum-footprint branch the backward
                            # kernel holds the local intersection coordinates fixed.
                            fixed_hit = (hit / s[:, :2]).detach() * s[:, :2]
                            fixed_z = center[ids, 2] + (fixed_hit * basis[ids, 2, :2]).sum(-1)
                            depth = torch.where(cost <= lowpass, depth, fixed_z + (depth - fixed_z).detach())
                        cost = torch.minimum(cost, lowpass)
                        normal = F.pad(torch.zeros_like(hit), (0, 1), value=1.0)
                        valid = dz.abs() > 1e-8
                    elif mode == "gggs":
                        cost, depth, precision, normal = conditional_ray(
                            ray, [item[ids] for item in conditional]
                        )
                        valid = (center[ids, 2] > cfg.near).expand_as(depth)
                    else:
                        v, u = direction / s, o / s
                        precision = v.square().sum(-1).clamp_min(1e-12)
                        depth = -(u * v).sum(-1) / precision
                        offset = u + depth[..., None] * v
                        cost = offset.square().sum(-1)
                        # The gradient of the ray-peak depth gives the normal of
                        # the conditional-depth plane at the ray's closest point.
                        normal = -direction / s.square()
                        valid = torch.ones_like(depth, dtype=torch.bool)
                    if author_disk:
                        valid = valid & (depth >= cfg.near)
                    elif not author_quadric:
                        valid = valid & (depth > cfg.near) & (depth < cfg.far)
                    if mode == "qgs":
                        valid = valid & (cost <= cfg.sigma_extent**2)
                    opacity = torch.where(
                        valid, scene.opacities[ids] * (-0.5 * cost).exp(), 0.0
                    )
                    alpha = opacity.clamp(max=0.99)
                    if author_quadric or author_disk:
                        alpha = opacity + (alpha - opacity).detach()
                    alpha = torch.where(alpha >= 1 / 255, alpha, 0.0)
                    depth = torch.where(valid, depth, 0.0)
                    if author_quadric:
                        order, final_flush = quadric_blend_order(depth, alpha, tile_depth)
                    elif mode in ("2dgs", "gggs"):
                        order = center[ids, 2].argsort(stable=True).expand_as(depth)
                    else:
                        order = depth.argsort(dim=-1, stable=True)
                    a, t = alpha.gather(-1, order), depth.gather(-1, order)
                    a = torch.where((1 - a).cumprod(-1) >= 1e-4, a, 0.0)
                    remain = (1 - a).cumprod(-1)
                    weight = F.pad(remain[..., :-1], (1, 0), value=1.0) * a
                    mass = weight.sum(-1, keepdim=True)
                    rgb = (weight[..., None] * colors[ids][order]).sum(-2) + remain[
                        ..., -1:
                    ] * background
                    normals = F.normalize(
                        torch.einsum("nij,pnj->pni", basis[ids], normal), dim=-1
                    )
                    facing = physical_center[ids] if author_disk else ray[:, None]
                    normals = torch.where(
                        (normals * facing).sum(-1, keepdim=True) > 0,
                        -normals,
                        normals,
                    )
                    nsum = (
                        weight[..., None]
                        * normals.gather(1, order[..., None].expand(-1, -1, 3))
                    ).sum(-2)
                    expected = (weight * t).sum(-1, keepdim=True) / mass.clamp_min(1e-8)
                    # 2DGS uses the last contributor before T crosses one half.
                    before = F.pad(remain[..., :-1], (1, 0), value=1.0) > 0.5
                    positions = torch.arange(a.shape[-1], device=a.device)
                    last = torch.where(before & (a > 0), positions, -1).amax(
                        -1, keepdim=True
                    )
                    median = torch.where(
                        last >= 0, t.gather(-1, last.clamp_min(0)), 0.0
                    )
                    if author_quadric:
                        # The kernel stores the queue scan index of the median.
                        # All hits emitted at that index receive its derivative.
                        shared = final_flush.gather(-1, last.clamp_min(0))
                        tail_depth = torch.where(final_flush & (a > 0), t, 0.0).sum(-1, keepdim=True)
                        median = torch.where(shared & (last >= 0), median.detach() + (tail_depth - tail_depth.detach()), median)
                    surface_alpha = mass
                    extent_penalty = mass * 0.0
                    if mode == "sof":
                        # Close to T=0.5 one float32 ulp can materially shift
                        # the log-root. Retain precision through the product.
                        before = F.pad(remain[..., :-1], (1, 0), value=1.0)
                        ordered_precision = precision.gather(-1, order)
                        median, surface_alpha = sorted_solid_depth(
                            t, ordered_precision, a, before, median,
                            peak_adjoint=getattr(cfg, "behavior", "author") == "author",
                        )
                        median, surface_alpha = median.to(t), surface_alpha.to(t)
                        half_width = (
                            (
                                2
                                * (255 * a.detach()).clamp_min(1.0).log()
                                / ordered_precision
                            )
                            .clamp_min(1e-16)
                            .sqrt()
                        )
                        ndc_scale = cfg.near * cfg.far / (cfg.far - cfg.near)
                        extent_penalty = torch.where(
                            a > 0,
                            ndc_scale
                            * before
                            * half_width
                            / t.clamp_min(cfg.near).square(),
                            0.0,
                        ).sum(-1, keepdim=True)
                        rendered = median
                    elif mode == "gggs":
                        if getattr(cfg, "behavior", "author") == "author":
                            median = gggs_median(t, precision.gather(-1, order), a, median,
                                                 ray.norm(dim=-1, keepdim=True))
                        else:
                            median = surface_quantile(
                                depth, precision, alpha, mode, cfg.near, cfg.far
                            )
                            median = torch.where(mass >= 0.55, median, 0.0)
                        rendered = median
                    else:
                        rendered = expected.lerp(
                            median, getattr(cfg, "depth_ratio", 0.0)
                        )
                    if author_quadric:
                        # These constants define QGS's depth normalization,
                        # independently of the center cull and ray test.
                        valid_z = torch.where(a > 0, t, 1.0)
                        mapped = (1 - 0.2 / valid_z) * (100 / 99.8)
                    else:
                        mapped = (1 - cfg.near / t.clamp_min(cfg.near)) * cfg.far / (cfg.far - cfg.near)
                    # Depth order can cross between oriented disks, even when
                    # the compositing order is fixed by their center depth.
                    sorted_depth, index = mapped.sort(dim=-1)
                    sorted_weight = weight.gather(-1, index)
                    difference = sorted_depth * sorted_weight.cumsum(-1) - (
                        sorted_depth * sorted_weight
                    ).cumsum(-1)
                    l1 = 2 * (sorted_weight * difference).sum(-1, keepdim=True)
                    sof_distortion = mode == "sof" and getattr(cfg, "behavior", "author") == "author"
                    detach_weights = author_quadric or sof_distortion
                    l2_weight = weight.detach() if detach_weights else weight
                    l2_mass = mass.detach() if detach_weights else mass
                    mean = (l2_weight * mapped).sum(-1, keepdim=True) / l2_mass.clamp_min(
                        1e-12
                    )
                    l2 = l2_mass * (l2_weight * (mapped - mean).square()).sum(
                        -1, keepdim=True
                    )
                    chunks.append(
                        torch.cat(
                            (
                                rgb,
                                surface_alpha,
                                rendered,
                                nsum,
                                l1,
                                l2,
                                median,
                                extent_penalty,
                            ),
                            -1,
                        )
                    )
                row.append(torch.cat(chunks).reshape(*block.shape[:2], 12))
            parts.append(torch.cat(row, 1))
        rgb, alpha, depth, nsum, l1, l2, median, extent = torch.cat(parts).to(scene.means).split(
            (3, 1, 1, 3, 1, 1, 1, 1), -1
        )
        normals = (
            nsum / alpha.clamp_min(1e-8)
            if mode == "gggs"
            else F.normalize(nsum, dim=-1)
        )
        result = RenderOutput(
            rgb,
            alpha,
            depth,
            normals,
            l1,
            l2,
            median,
            rgb,
            alpha * 0,
            screen,
            torch.where(visible, radii, 0.0).to(scene.means),
            nsum,
        )
        result.solid_extent = extent
        return result
