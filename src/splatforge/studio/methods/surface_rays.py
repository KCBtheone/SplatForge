"""Ray intersections and transmittance for the surface-splat recipes."""

import math

import torch
import torch.nn.functional as F

from ...providers.torch.gaussian.reference import pixel_rays, rotation_matrix, sh_color
from ..native_kernels import (
    quadric_footprint,
    solid_blend_order,
    solid_field_forward,
    stochastic_median_forward,
    surface_composite,
)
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


def _fused_rotation(quats):
    """Build a local basis using fused quaternion products."""
    w, x, y, z = F.normalize(quats, dim=-1).unbind(-1)
    yy, zz = y.square(), z.square()
    return torch.stack((
        1 - 2 * torch.addcmul(zz, y, y),
        2 * torch.addcmul(-w * z, x, y),
        2 * torch.addcmul(x * z, w, y),
        2 * torch.addcmul(w * z, x, y),
        1 - 2 * torch.addcmul(zz, x, x),
        2 * torch.addcmul(-w * x, y, z),
        2 * torch.addcmul(x * z, -w, y),
        2 * torch.addcmul(w * x, y, z),
        1 - 2 * torch.addcmul(yy, x, x),
    ), dim=-1).reshape(-1, 3, 3)


def _quadric_local_direction(ray, basis):
    x, y, z = ray.split(1, dim=-1)
    bx, by, bz = basis.unbind(-2)
    return torch.addcmul(y * by, x, bx) + z * bz


class _QuadricAuthorRoots(torch.autograd.Function):
    @staticmethod
    def forward(ctx, origin, direction, scales):
        # The signed local quadratic is written without scaling the z term
        # to one. Small leading coefficients amplify rounding at this step.
        safe = scales.abs().clamp_min(1e-8).copysign(scales)
        inv_x, inv_y = safe[..., :2].square().reciprocal().copysign(safe[..., :2]).unbind(-1)
        inv_z = safe[..., 2].reciprocal()
        dx, dy, dz = direction.unbind(-1)
        ox, oy, oz = origin.unbind(-1)
        a = torch.addcmul((inv_y * dy) * dy, inv_x * dx, dx)
        mixed = torch.addcmul((inv_y * oy) * dy, inv_x * ox, dx)
        b = torch.addcmul(2 * mixed, -inv_z, dz)
        offset = torch.addcmul((inv_y * oy) * oy, inv_x * ox, ox)
        c = torch.addcmul(offset, -inv_z, oz)
        aw, bw, cw = a.double(), b.double(), c.double()
        disc = (bw.square() - 4 * aw * cw).to(a)
        valid = (a != 0) & (disc >= 0)
        inverse = torch.where(valid, 2 * a, 1.0).reciprocal()
        span = disc.clamp_min(0).sqrt()
        side = a.sign().unsqueeze(-1) * a.new_tensor([-1, 1])
        # Keep the half-gap in renderer precision and the midpoint in double.
        midpoint = (-bw * inverse).unsqueeze(-1)
        branch = side * (span * inverse).unsqueeze(-1)
        roots = (midpoint + branch).to(a)
        ctx.save_for_backward(origin, direction, inv_x, inv_y, inv_z,
                              b, c, inverse, span, side, roots, valid)
        ctx.mark_non_differentiable(valid)
        return roots, valid

    @staticmethod
    def backward(ctx, grad_roots, _grad_valid):
        origin, direction, inv_x, inv_y, inv_z, b, c, inverse, span, side, roots, valid = ctx.saved_tensors
        active = (valid & (span > 0) & inverse.isfinite()).unsqueeze(-1) & roots.isfinite()
        roots = torch.where(active, roots, 0.0)
        grad_roots = torch.where(active, grad_roots, 0.0)
        inv_disc = torch.where(span > 0, span, 1.0).reciprocal()
        slope = side * inv_disc.unsqueeze(-1)
        inv = torch.where(inverse.isfinite(), inverse, 0.0).unsqueeze(-1)
        da = ((2 * (grad_roots * inv)).double() * (-roots - c.double().unsqueeze(-1) * slope)).to(b)
        db = (grad_roots.double() * (b.double().unsqueeze(-1) * slope - 1) * inv).to(b)
        dc = -grad_roots * slope
        da, db, dc = (part.sum(dim=-1, keepdim=True) for part in (da, db, dc))
        metric = 2 * torch.stack((inv_x, inv_y), dim=-1)
        ray_xy = direction[..., :2] * metric
        origin_xy = origin[..., :2] * metric
        d_origin = torch.addcmul(dc * origin_xy, db, ray_xy)
        d_direction = torch.addcmul(db * origin_xy, da, ray_xy)
        origin_grad = torch.cat((d_origin, -dc * inv_z[..., None]), -1)
        direction_grad = torch.cat((d_direction, -db * inv_z[..., None]), -1)
        return origin_grad.sum_to_size(origin.shape), direction_grad, None


class _QuadricAuthorArc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, radius, bend):
        safe_bend = torch.where(bend != 0, bend, 1.0)
        shape = 2 * safe_bend * radius
        slope = torch.addcmul(torch.ones_like(shape), shape, shape).sqrt()
        argument = (slope + shape).clamp_min(torch.finfo(shape.dtype).tiny)
        logarithm = argument.log2() * math.log(2)
        integrated = logarithm * (4 * safe_bend).reciprocal()
        arc = (integrated.double() + 0.5 * radius.double() * slope.double()).to(radius)
        ctx.save_for_backward(radius, bend, slope, arc)
        return arc

    @staticmethod
    def backward(ctx, grad_arc):
        radius, bend, slope, arc = ctx.saved_tensors
        safe_bend = torch.where(bend != 0, bend, 1.0)
        # Differentiate the two terms at the rounded arc value. Near a
        # saddle's asymptote the final subtraction can lose precision.
        chain = grad_arc * slope / (2 * safe_bend)
        grad_bend = torch.addcmul(-(grad_arc * arc / safe_bend), 2 * radius, chain)
        return grad_arc * slope, grad_bend


def quadric_intersection(
    origin, direction, scales, near, far, extent, *, author_kernel=False, positive=True, native_cuda=False,
):
    """First supported forward hit on z = kx*x^2 + ky*y^2, in local coordinates."""
    xy = origin[..., :2]
    uv = direction[..., :2]
    radii = scales[..., :2].abs().clamp_min(1e-8)
    curvature = scales[..., 2:] * scales[..., :2].sign() / radii.square()
    if author_kernel:
        # Scale updates come through the footprint and normal at the hit.
        roots, good = _QuadricAuthorRoots.apply(origin, direction, scales.detach())
    else:
        a = (curvature * uv.square()).sum(-1)
        b = 2 * (curvature * uv * xy).sum(-1) - direction[..., 2]
        c = (curvature * xy.square()).sum(-1) - origin[..., 2]
        disc = b.square() - 4 * a * c
        q = -0.5 * (b + torch.where(b >= 0, 1.0, -1.0) * disc.clamp_min(1e-20).sqrt())
        linear = a.abs() < 1e-8
        linear_hit = _div(-c, b)
        # Retain dz/da = -z²/b at the plane limit, including a = 0.
        linear_hit = linear_hit - _div(a * linear_hit.square(), b + 2 * a * linear_hit)
        first = torch.where(linear, linear_hit, _div(q, a))
        second = torch.where(linear, first, _div(c, q))
        roots = torch.stack((torch.minimum(first, second), torch.maximum(first, second)), -1)
        good = ((disc >= 0) | linear) & (~linear | (b.abs() > 1e-12))
    in_range = torch.isfinite(roots) if author_kernel else (roots > near) & (roots < far)
    supported_roots = torch.where(in_range, roots, 0.0)
    hit = torch.addcmul(xy.unsqueeze(-2), supported_roots.unsqueeze(-1), uv.unsqueeze(-2))
    if author_kernel:
        # Off-support roots cannot contribute to either map or adjoint.
        hit = torch.where((good.unsqueeze(-1) & in_range)[..., None], hit, 0.0)
    if author_kernel and native_cuda and hit.dtype == torch.float32:
        distance2, footprint_valid = quadric_footprint(hit, scales)
    elif author_kernel:
        x, y = hit.unbind(dim=-1)
        radial2 = ((x.square() + y.square()).double() + 1e-7).to(x)
        cos2, sin2 = x.square() / radial2, y.square() / radial2
        inv_x, inv_y = radii.square().reciprocal().unsqueeze(-2).unbind(dim=-1)
        sign_x, sign_y = scales[..., :2].sign().unsqueeze(-2).unbind(dim=-1)
        bend = scales[..., 2:] * torch.addcmul((sign_y * inv_y) * sin2, sign_x * inv_x, cos2)
        arc = _QuadricAuthorArc.apply(radial2.sqrt(), bend)
        radial_precision = torch.addcmul(inv_y * sin2, inv_x, cos2)
        distance2 = arc.square() * radial_precision
        footprint_valid = (bend != 0) & distance2.isfinite()
    else:
        radial2 = hit.square().sum(-1).clamp_min(1e-20)
        radial = hit.square() / radial2.unsqueeze(-1)
        bend = (radial * curvature.unsqueeze(-2)).sum(-1)
        u = 2 * bend * radial2.sqrt()
        ratio = torch.where(u.abs() < 1e-3, 1 - u.square() / 6, _div(torch.asinh(u), u))
        arc_ratio = 0.5 * ((1 + u.square()).sqrt() + ratio)
        distance2 = (hit / radii.unsqueeze(-2)).square().sum(-1) * arc_ratio.square()
    valid = good.unsqueeze(-1) & in_range & (distance2 <= extent**2)
    if author_kernel:
        valid = valid & footprint_valid
    which = (~valid[..., :1]).long()
    z = supported_roots.gather(-1, which).squeeze(-1)
    norm2 = distance2.gather(-1, which).squeeze(-1)
    p = hit.gather(-2, which.unsqueeze(-1).expand(*which.shape, 2)).squeeze(-2)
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


def conditional_gaussians(center, basis, scales, near, *, training_adjoint=False, view_limit=None):
    """Project covariance to (x/z,y/z,radial distance) at the anchor."""
    z = center[:, 2].clamp_min(near)
    uv = center[:, :2] / z[:, None]
    projected_uv = uv if view_limit is None else uv.clamp(-view_limit, view_limit)
    ray = F.pad(projected_uv, (0, 1), value=1.0)
    xy = torch.eye(2, device=center.device, dtype=center.dtype).expand(len(z), 2, 2)
    projection = torch.cat((xy, -projected_uv[:, :, None]), dim=-1) / z[:, None, None]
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
    projected_normal = -(local_center_ray / scales.square())
    normal = F.normalize((basis @ projected_normal[..., None]).squeeze(-1), dim=-1)
    if training_adjoint:
        # The CUDA normal adjoint projects onto the tangent of the unit
        # normal using the norm of that unit vector in its denominator.
        scale = (projected_normal.norm(dim=-1) / precision).detach()
        normal = normal.detach() + scale[:, None] * (normal - normal.detach())
        # The GGGS scale-of-ray adjoint differentiates the direction's
        # Euclidean norm, but holds its numerator direction fixed for centers.
        fixed_direction = (ray.detach()[:, None] @ basis).squeeze(1)
        precision = (fixed_direction / scales).square().sum(-1) / ray.square().sum(-1)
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


GGGS_TILE = 16
SOF_TILE = 16


def gggs_tile_bounds(pixel_center, footprint, focal, width, height):
    """Bin GGGS's projected covariance in integer-centered tile coordinates."""
    horizontal, shear, vertical = (footprint * focal[[0, 1, 1]]).unbind(-1)
    trace_half = 0.5 * (horizontal.square() + shear.square() + vertical.square())
    determinant = (horizontal * vertical).square()
    eigenvalue = trace_half + (trace_half.square() - determinant).clamp_min(0.1).sqrt()
    radius = (3 * eigenvalue.sqrt()).ceil()
    offset = radius[:, None]
    grid = pixel_center.new_tensor([(width + GGGS_TILE - 1) // GGGS_TILE,
                                    (height + GGGS_TILE - 1) // GGGS_TILE])
    lower = ((pixel_center - offset) / GGGS_TILE).floor().clamp_min(0).minimum(grid)
    upper = ((pixel_center + offset + GGGS_TILE - 1) / GGGS_TILE).floor().clamp_min(0).minimum(grid)
    return radius, lower, upper


def _solid_tile_bounds(center, basis, scales, opacity, screen, focal, width, height, near):
    size = focal.new_tensor([width, height])
    z = center[:, 2:].clamp_min(near)
    limit = 0.65 * size / focal
    uv = (center[:, :2] / z).clamp(-limit, limit)
    jacobian = torch.cat((torch.eye(2, device=center.device, dtype=center.dtype).expand(len(center), -1, -1),
                          -uv[..., None]), dim=-1) * (focal / z)[..., None]
    projected = jacobian @ (basis * scales[:, None])
    covariance = projected @ projected.transpose(-1, -2)
    variance = covariance.diagonal(dim1=-2, dim2=-1)
    half_trace = 0.5 * variance.sum(-1)
    determinant = variance.prod(-1) - covariance[:, 0, 1].square()
    radius = (half_trace + (half_trace.square() - determinant).clamp_min(0.01).sqrt()).sqrt()
    extent = (2 * (255 * opacity).clamp_min(1.0).log()).sqrt().clamp_max(3.33)
    offset = extent[:, None] * variance.sqrt()
    grid = (size / SOF_TILE).ceil()
    lower = ((screen - 0.5 - offset) / SOF_TILE).floor().clamp_min(0).minimum(grid)
    upper = ((screen - 0.5 + offset) / SOF_TILE).ceil().clamp_min(0).minimum(grid)
    visible = ((center[:, 2] > near) & (opacity >= 1 / 255) & (determinant > 0)
               & (lower < upper).all(-1))
    return (extent * radius).ceil(), lower, upper, visible, covariance


def _solid_dot(u, v):
    ux, uy, uz = u.unbind(-1)
    vx, vy, vz = v.unbind(-1)
    return torch.addcmul(torch.addcmul(ux * vx, uy, vy), uz, vz)


def _solid_precision_dot(u, v):
    ux, uy, uz = u.unbind(-1)
    vx, vy, vz = v.unbind(-1)
    return torch.addcmul(torch.addcmul(uy * vy, ux, vx), uz, vz)


def _solid_ray_coefficients(center, basis, scales):
    # Evaluate a camera ray r as A*t^2 + B*t + C using the precision
    # matrix in camera coordinates and the camera's local Gaussian offset.
    inverse_variance = (scales.double().square() + 1e-7).reciprocal()
    scaled_basis = (basis.double() * inverse_variance[:, None]).to(basis)
    offset = _solid_dot(-center[:, None], basis.transpose(-1, -2))
    matrix = _solid_precision_dot(scaled_basis[:, :, None], basis[:, None])
    ij = torch.arange(3, device=basis.device)
    matrix = matrix[:, torch.minimum(ij[:, None], ij), torch.maximum(ij[:, None], ij)]
    linear = _solid_precision_dot(scaled_basis, offset[:, None])
    constant = _solid_dot(offset.square().double(), inverse_variance).to(basis)
    return matrix, linear, constant


@torch.no_grad()
def _solid_order_keys(pixel, covariance, matrix, linear, focal, principal, left, top):
    corner = pixel.new_tensor([left, top])
    end = corner + SOF_TILE - 1
    edge = torch.where(pixel < corner, corner, end)
    outside = (pixel < corner) | (pixel > end)
    variance = covariance.diagonal(dim1=-2, dim2=-1).flip(-1).clamp_min(1e-12)
    tangency = pixel - (covariance[:, 0, 1:2] / variance) * (pixel - edge).flip(-1)
    anchor = torch.where(outside.flip(-1), tangency.maximum(corner).minimum(end), edge)
    anchor = torch.where(outside.any(-1, keepdim=True), anchor, pixel)

    def direction(points):
        return F.normalize(F.pad((points - principal) / focal, (0, 1), value=1.0), dim=-1)

    def distance(ray):
        projected = _solid_dot(matrix, ray[..., None, :])
        return -_solid_dot(linear, ray) / _solid_dot(projected, ray).clamp_min(1e-5)

    stages = []
    for block in (4, 2):
        coord = torch.arange(SOF_TILE // block, device=pixel.device, dtype=pixel.dtype)
        y, x = torch.meshgrid(coord * block + block / 2, coord * block + block / 2, indexing="ij")
        cell_center = torch.stack((x, y), dim=-1).reshape(-1, 2) + corner
        stages.append(distance(direction(cell_center)[:, None, :]))
    return distance(direction(anchor)).clamp_min(-8).argsort(stable=True), *stages


def _solid_project(vector, x, y):
    a, b, c = vector.unbind(-1)
    return torch.addcmul(b * y, a, x) + c


def _solid_ray(ray, matrix, linear, constant):
    x, y = ray[:, :1], ray[:, 1:2]
    projected = _solid_project(matrix, x[..., None], y[..., None])
    quadratic = _solid_project(projected, x, y).clamp_min(1e-12)
    linear = 2 * _solid_project(linear, x, y)
    peak = -0.5 * linear / quadratic
    cost = torch.addcmul(constant, -0.25 * linear, linear / quadratic)
    cost = cost + (cost.clamp_min(0.0) - cost).detach()
    length = (projected.square().sum(dim=-1, keepdim=True) + 1e-7).sqrt()
    return peak, cost, -projected / length, quadratic, linear


def _author_solid_maps(
    peak, quadratic, linear, constant, opacity, alpha, before, index, median, ndc_scale,
    *, native_cuda=False,
):
    opacity = opacity.to(peak)
    base = opacity.clamp_min(1 / 255)
    if native_cuda:
        hit_depth, samples, occupancy = solid_field_forward(
            peak, quadratic, linear, constant, opacity, alpha, before, index,
        )
    else:
        # The Gaussian response at the crossing is the difference of two
        # reciprocals, which is sensitive to rounding near half transmittance.
        crosses = (before > 0.5) & (before * (1 - alpha) < 0.5)
        response = (base.reciprocal().double() - 0.5 / (before * base).double().clamp_min(1e-20)).to(base)
        shifted = constant + 2 * response.clamp_min(1e-20).log()
        discriminant = torch.addcmul(linear.square(), -4 * quadratic, shifted)
        crossing = ((-linear - (discriminant.abs() + 1e-9).sqrt()) * 0.5) / quadratic
        hit_depth = torch.where(crosses, crossing, peak).gather(-1, index.clamp_min(0))
        hit_depth = torch.where(index >= 0, hit_depth, 0.0)
    # Training differentiates the selected Gaussian peak.
    depth = hit_depth.detach() + (median - median.detach())

    # Query the camera-side Gaussian tail at a fixed depth. On the far
    # side of a peak, its opacity stays at the peak value.
    query = depth.detach()
    field_cost = torch.addcmul(linear * query, quadratic * query, query) + constant
    field_cost = field_cost + (field_cost.clamp_min(0.0) - field_cost).detach()
    evaluated = opacity * (-0.5 * field_cost).exp()
    evaluated = evaluated + (evaluated.clamp_max(0.99) - evaluated).detach()
    hit = torch.where((alpha > 0) & (query < peak), evaluated, alpha)
    if native_cuda:
        hit = samples + (hit - hit.detach())
    vacancy = 1 - hit
    if not native_cuda:
        occupancy = 1 - vacancy.prod(-1, keepdim=True)
    prefix = F.pad(vacancy[..., :-1].cumprod(-1), (1, 0), value=1.0)
    slope = ((1 - occupancy - prefix * hit) / vacancy).detach()
    occupancy = occupancy.detach() + ((hit - hit.detach()) * slope).sum(-1, keepdim=True)

    edge = constant - 2 * (255 * base.detach()).log()
    span = torch.addcmul(linear.square(), -4 * quadratic, edge)
    span = span + (span.abs() - span).detach()
    spread = (span + 1e-9).sqrt() * (2 * quadratic) / linear.square().clamp_min(1e-12)
    extent = ndc_scale * torch.where(alpha > 0, before.detach() * spread, 0.0).sum(-1, keepdim=True)
    return depth, occupancy, extent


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


def _gggs_radial_search(peak, inverse_width, alpha, anchor, tail):
    lower = (anchor - 0.4).clamp_min(0.0)
    upper = (anchor + 0.4).clamp_min(0.0)
    positions = torch.arange(9, dtype=peak.dtype, device=peak.device)
    near_sample = far_sample = torch.ones_like(lower)
    bracket = tail <= 0.45
    for level in range(5):
        step = (upper - lower) / 8
        offsets = positions if level == 0 else positions[1:-1]
        query = torch.addcmul(lower, step, offsets)
        delta = (query[..., None] - peak[:, None]) * inverse_width[:, None]
        profile = torch.where(inverse_width[:, None] > 0, (-0.5 * delta.square()).exp(), 0.0)
        opacity = alpha[:, None]
        hit = torch.addcmul(torch.ones_like(profile), -opacity, profile)
        vacancy = torch.where(query[..., None] > peak[:, None], 1 - opacity, hit) * hit.rsqrt()
        samples = vacancy.prod(-1)
        if level == 0:
            bracket = bracket & (samples[:, :1] >= 0.5) & (samples[:, -1:] <= 0.5)
        else:
            samples = torch.cat((near_sample, samples, far_sample), dim=-1)
        bin_index = torch.where(samples[:, :8] >= 0.5, positions[:8], 0).amax(-1, keepdim=True)
        near_sample = samples.gather(-1, bin_index.long())
        far_sample = samples.gather(-1, bin_index.long() + 1)
        upper = torch.addcmul(lower, step, bin_index + 1)
        lower = torch.addcmul(lower, step, bin_index)
    fraction = _div(near_sample - 0.5, near_sample - far_sample).clamp(0.0, 1.0)
    return torch.where(bracket, lower * (1 - fraction) + upper * fraction, 0.0)


def gggs_median(ordered_peaks, precision, alpha, coarse_depth, ray_length, *, native_cuda=False):
    radial_peak = ordered_peaks * ray_length
    inverse_width = precision.sqrt() / ray_length
    tail = (1 - alpha).prod(-1, keepdim=True)
    search = stochastic_median_forward if native_cuda else _gggs_radial_search
    with torch.no_grad():
        radial_depth = search(radial_peak, inverse_width, alpha, coarse_depth * ray_length, tail)
    # The depth VJP uses the half-transmittance equation at the sampled root.
    delta = (radial_depth - radial_peak) * inverse_width
    envelope = alpha * (-0.5 * delta.square()).exp()
    log_vacancy = 0.5 * torch.log1p(-envelope)
    log_vacancy = torch.where(radial_depth > radial_peak, torch.log1p(-alpha) - log_vacancy, log_vacancy)
    derivative = (0.25 * envelope * delta.abs() * inverse_width / (1 - envelope)).sum(-1, keepdim=True)
    log_tail = 0.5 * log_vacancy.sum(-1, keepdim=True)
    correction = (log_tail - log_tail.detach()) / derivative.detach().clamp_min(1e-7)
    return torch.where(radial_depth > 0, (radial_depth + correction) / ray_length, 0.0)


class SurfaceRayRenderer:
    def __init__(self, config, *, mode, **unused):
        self.config, self.mode = config, mode
        if mode == "gggs" and getattr(config, "fused_rasterizer", False):
            self.render_training = self.render

    def render(self, scene, camera, *, selected=None, geometric=True):
        cfg, mode = self.config, self.mode
        native_cuda = getattr(cfg, "native_cuda", False)
        if native_cuda and not scene.means.is_cuda:
            raise ValueError("surface-rays CUDA compositing requires CUDA scene tensors")
        author_quadric = mode == "qgs" and getattr(cfg, "behavior", "author") == "author"
        author_disk = mode == "2dgs" and getattr(cfg, "behavior", "author") == "author"
        author_solid = mode == "sof" and getattr(cfg, "behavior", "author") == "author"
        author_stochastic = mode == "gggs" and getattr(cfg, "behavior", "author") == "author"
        if author_solid and not native_cuda:
            # Keep the tensor reference stable across CPU and CUDA near a
            # half-transmittance crossing, where the logarithm amplifies error.
            camera = camera.to(scene.means.device, dtype=torch.float64)
        rotation = camera.world_to_camera[:3, :3]
        quats = scene.quats.to(rotation)
        fast_projection = author_stochastic and getattr(cfg, "fused_projection", False)
        if not fast_projection:
            basis = rotation @ (_fused_rotation(quats) if author_quadric or author_solid else rotation_matrix(quats))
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
            if author_solid:
                center = physical_center.detach() + (center - center.detach())
        if author_quadric:
            x, y, z_local = (-center).split(1, dim=-1)
            bx, by, bz = basis.unbind(dim=1)
            origin = torch.addcmul(torch.addcmul(x * bx, y, by), z_local, bz)
        elif not fast_projection:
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
            if getattr(cfg, "fused_rasterizer", False):
                if not native_cuda or cfg.tile_size != 16 or selected is not None:
                    raise ValueError("unsupported fused QGS configuration or selection")
                from ...providers.torch.gaussian.quadric_raster import render_patches

                return render_patches(scene, camera, cfg, origin, center, basis, lower, upper, visible,
                                      screen, radii)
        footprint = screen
        if mode == "2dgs":
            footprint, radii, bounded = disk_footprint(
                physical_center if author_disk else center, basis, scales, camera.K, cfg.sigma_extent
            )
            visible = (center[:, 2] > cfg.near) & bounded
            if getattr(cfg, "fused_rasterizer", False):
                if not author_disk or not native_cuda or cfg.tile_size != 16 or selected is not None:
                    raise ValueError("unsupported fused tangent-disk configuration or selection")
                from ...providers.torch.gaussian.disk_raster import render_disks

                return render_disks(scene, camera, cfg, center, basis, scales, footprint, radii, visible, screen)
            if not author_disk:
                visible = visible & (center[:, 2] < cfg.far)
        if mode == "gggs":
            view_limit = 0.65 * focal.new_tensor([camera.width, camera.height]) / focal if author_stochastic else None
            if fast_projection:
                if not getattr(cfg, "fused_rasterizer", False):
                    raise ValueError("GGGS fused projection requires the fused rasterizer")
                from ...providers.torch.gaussian.stochastic_raster import project_stochastic

                conditional = project_stochastic(center, quats, scales, rotation, view_limit, cfg.near)
            else:
                conditional = conditional_gaussians(center, basis, scales, cfg.near,
                                                    training_adjoint=author_stochastic, view_limit=view_limit)
            if author_stochastic:
                radii, tile_min, tile_max = gggs_tile_bounds(
                    screen - 0.5, conditional[1], focal, camera.width, camera.height,
                )
                visible = (center[:, 2] > cfg.near) & (tile_min < tile_max).all(-1)
                if getattr(cfg, "fused_rasterizer", False):
                    if not native_cuda or cfg.tile_size != 16 or selected is not None:
                        raise ValueError("unsupported GGGS tile size or selection")
                    from ...providers.torch.gaussian.stochastic_raster import render_stochastic

                    return render_stochastic(scene, camera, cfg, conditional, tile_min, tile_max,
                                             visible, screen, radii, geometric)
        if author_solid:
            radii, tile_min, tile_max, visible, solid_footprint = _solid_tile_bounds(
                center, basis, scales, scene.opacities, screen, focal,
                camera.width, camera.height, cfg.near,
            )
            solid_matrix, solid_linear, solid_constant = _solid_ray_coefficients(center, basis, scales)
            if getattr(cfg, "fused_rasterizer", False):
                if not native_cuda or cfg.tile_size != 16 or selected is not None:
                    raise ValueError("unsupported SOF selection or tile configuration")
                from ...providers.torch.gaussian.solid_raster import render_solids

                return render_solids(scene, camera, cfg, solid_matrix, solid_linear, solid_constant,
                                     tile_min, tile_max, visible, screen, radii, solid_footprint)
        sort_center = center.norm(dim=-1) if author_stochastic else center[:, 2]
        colors = sh_color(scene.sh, scene.means - camera.origin.to(scene.means), degree=scene.sh_degree)
        if author_quadric or author_solid:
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
        tile = (SOF_TILE if author_solid else
                GGGS_TILE if author_stochastic or author_quadric else cfg.tile_size)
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
                elif author_stochastic or author_solid:
                    cell = tile_min.new_tensor([left // tile, top // tile])
                    live = visible & ((tile_min <= cell) & (tile_max > cell)).all(-1)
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
                            local = _quadric_local_direction(probe, basis[ids])
                            z_rep, _, _, found = quadric_intersection(
                                origin[ids], local, scene.signed_scales[ids], cfg.near, cfg.far,
                                cfg.sigma_extent, author_kernel=True, positive=False, native_cuda=native_cuda,
                            )
                            tile_depth = torch.where(found, z_rep.clamp_min(0), tile_depth)
                hierarchical_solid = author_solid and native_cuda and len(ids) > 4
                if hierarchical_solid:
                    solid_keys = _solid_order_keys(
                        screen[ids] - 0.5, solid_footprint[ids], solid_matrix[ids], solid_linear[ids],
                        focal, pp, left, top,
                    )
                for chunk_index, ray in enumerate(flat.split(batch)):
                    if not author_solid:
                        direction = (
                            _quadric_local_direction(ray[:, None], basis[ids]) if author_quadric
                            else torch.einsum("pi,nij->pnj", ray, basis[ids])
                        )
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
                            native_cuda=native_cuda,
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
                    elif author_solid:
                        depth, cost, normal, precision, linear = _solid_ray(
                            ray, solid_matrix[ids], solid_linear[ids], solid_constant[ids],
                        )
                        valid = torch.ones_like(depth, dtype=torch.bool)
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
                    if author_disk or author_solid:
                        valid = valid & (depth >= cfg.near)
                    elif not (author_quadric or author_stochastic):
                        valid = valid & (depth > cfg.near) & (depth < cfg.far)
                    if mode == "qgs":
                        valid = valid & (cost <= cfg.sigma_extent**2)
                    opacity = torch.where(
                        valid, scene.opacities[ids] * (-0.5 * cost).exp(), 0.0
                    )
                    alpha = opacity.clamp(max=0.99)
                    if author_quadric or author_disk or author_stochastic or author_solid:
                        alpha = opacity + (alpha - opacity).detach()
                    alpha = torch.where(alpha >= 1 / 255, alpha, 0.0)
                    depth = torch.where(valid, depth, 0.0)
                    if author_quadric:
                        order, final_flush = quadric_blend_order(depth, alpha, tile_depth)
                    elif mode in ("2dgs", "gggs"):
                        order = sort_center[ids].argsort(stable=True).expand_as(depth)
                    elif hierarchical_solid:
                        order = solid_blend_order(depth, alpha, *solid_keys, block.shape[1], chunk_index * batch)
                    else:
                        order = depth.argsort(dim=-1, stable=True)
                    normals = normal if mode == "gggs" or author_solid else F.normalize(
                        torch.einsum("nij,pnj->pni", basis[ids], normal), dim=-1
                    )
                    if not (author_stochastic or author_solid):
                        facing = physical_center[ids] if author_disk else ray[:, None]
                        normals = torch.where(
                            (normals * facing).sum(-1, keepdim=True) > 0,
                            -normals,
                            normals,
                        )
                    a, t = alpha.gather(-1, order), depth.gather(-1, order)
                    ordered_color = colors[ids][order]
                    ordered_normals = normals.gather(1, order[..., None].expand(-1, -1, 3))
                    if native_cuda:
                        a, remain, weight, rgb, nsum, mass, expected = surface_composite(
                            a, t, ordered_color, ordered_normals, background,
                            round_transmittance=author_solid,
                        )
                    else:
                        a = torch.where((1 - a).cumprod(-1) >= 1e-4, a, 0.0)
                        remain = (1 - a).cumprod(-1)
                        weight = F.pad(remain[..., :-1], (1, 0), value=1.0) * a
                        mass = weight.sum(-1, keepdim=True)
                        rgb = (weight[..., None] * ordered_color).sum(-2) + remain[..., -1:] * background
                        nsum = (weight[..., None] * ordered_normals).sum(-2)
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
                    if author_solid:
                        before = F.pad(remain[..., :-1], (1, 0), value=1.0)
                        median, surface_alpha, extent_penalty = _author_solid_maps(
                            t, precision.gather(-1, order), linear.gather(-1, order),
                            solid_constant[ids][order], scene.opacities[ids][order],
                            a, before, last, median, cfg.near * cfg.far / (cfg.far - cfg.near),
                            native_cuda=native_cuda,
                        )
                        rendered = median
                    elif mode == "sof":
                        before = F.pad(remain[..., :-1], (1, 0), value=1.0)
                        ordered_precision = precision.gather(-1, order)
                        median, surface_alpha = sorted_solid_depth(t, ordered_precision, a, before, median)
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
                        if author_stochastic:
                            median = gggs_median(t, precision.gather(-1, order), a, median,
                                                  ray.norm(dim=-1, keepdim=True), native_cuda=native_cuda)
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
