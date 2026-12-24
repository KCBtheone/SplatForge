"""Native foreground grid, sphere-initialized SDF and tangent-normal regularizer."""

import math
from itertools import product

import torch
from torch import nn
import torch.nn.functional as F

from ..native_kernels import grid_sample, grid_sample_torch


class ProgressiveGrid(nn.Module):
    levels = 16
    growth = 1.3195079107728942

    def __init__(self, profile, log2_size, *, native_cuda=False, dtu_addressing=False):
        super().__init__()
        self.native_cuda = native_cuda
        self.log2_size = log2_size
        self.tcnn = None
        self.channels, self.start_level = (2, 4) if profile == "dtu" else (4, 8)
        self.scales = [32 * self.growth**i - 1 for i in range(self.levels)]
        self.resolutions = [math.ceil(s) + 1 for s in self.scales]
        if dtu_addressing:
            # The single-precision log/exp schedule places level 5 just above
            # 128. Its table has 128^3 slots but needs hashed corner addresses.
            exponent = torch.tensor(self.growth, dtype=torch.float32).log2()
            dimensions = (32 * torch.exp2(exponent*torch.arange(self.levels))).ceil().int()
            self.register_buffer("lattice_sizes", dimensions)
            self.resolutions = dimensions.tolist()
        self.tables = nn.ParameterList()
        for resolution in self.resolutions:
            entries = min(2**log2_size, 8 * math.ceil(resolution**3 / 8))
            self.tables.append(nn.Parameter(torch.empty(entries, self.channels).uniform_(-1e-4, 1e-4)))
        self.register_buffer("corners", torch.tensor(list(product((0, 1), repeat=3))), persistent=False)

    def restore_layout(self, previous, updates):
        # An already trained dense layer cannot be reinterpreted as a hash
        # table. Before its first update no learned entry changes meaning.
        if previous is None and self.level_count(updates - 1) > 5:
            previous = self.lattice_sizes.new_tensor([math.ceil(s) + 1 for s in self.scales])
        if previous is not None:
            self.lattice_sizes.copy_(previous)
            self.resolutions = self.lattice_sizes.tolist()
        return self.lattice_sizes

    def level_count(self, step):
        return min(self.levels, self.start_level + max(step - 5000, 0) // 2000)

    def enable_tcnn(self):
        """Use the CUDA grid's native mixed-precision forward and adjoint."""
        if not self.native_cuda or self.channels != 2 or not self.tables[0].is_cuda:
            raise ValueError("tinycudann requires the CUDA DTU grid")
        import tinycudann

        with torch.cuda.device(self.tables[0].device):
            encoder = tinycudann.Encoding(3, dict(
                otype="HashGrid", n_levels=self.levels, n_features_per_level=self.channels,
                base_resolution=32, per_level_scale=self.growth, log2_hashmap_size=self.log2_size,
            ))
        if encoder.params.numel() != sum(t.numel() for t in self.tables):
            raise ValueError("tinycudann and Studio grid layouts disagree")
        # Studio owns the per-level weights, Adam moments, and checkpoint keys.
        # Pass the packed values functionally so autograd splits their gradient.
        encoder.params = None
        self.tcnn = encoder

    def forward(self, x, step, *, background=False):
        count = self.levels if background else self.level_count(step)
        if self.tcnn is not None:
            params = torch.cat([table.flatten() for table in self.tables])
            encoded = torch.func.functional_call(
                self.tcnn, {"params": params}, (x.reshape(-1, 3).contiguous(),)
            ).float().reshape(*x.shape[:-1], self.channels * self.levels)
            if background:
                return encoded
            active = count * self.channels
            return torch.cat((2 * x - 1, F.pad(encoded[..., :active],
                                               (0, encoded.shape[-1] - active))), dim=-1)
        result = [] if background else [2 * x - 1]
        for i in range(count):
            table = self.tables[i]
            resolution = self.resolutions[i]
            dense_resolution = resolution if resolution**3 <= len(table) else 0
            if self.native_cuda:
                features = grid_sample(x, table, self.scales[i], dense_resolution)
            else:
                features = grid_sample_torch(x, table, self.corners, self.scales[i], dense_resolution)
            result.append(features)
        if count < self.levels:
            result.append(x.new_zeros(*x.shape[:-1], self.channels * (self.levels - count)))
        return torch.cat(result, dim=-1)


def radiance_network(features, *, background=False, legacy_background=False):
    layers = []
    width = features + 16 + (0 if background else 3)
    size = 64 if background else 128
    for _ in range(1 if background and legacy_background else 2):
        linear = nn.Linear(width, size)
        layers.extend([linear if background else nn.utils.parametrizations.weight_norm(linear), nn.ReLU()])
        width = size
    rgb = nn.Linear(width, 3)
    return nn.Sequential(*layers, rgb if background else nn.utils.parametrizations.weight_norm(rgb), nn.Sigmoid())


@torch.no_grad()
def initialize_dtu_networks(scene, seed):
    """Initialize the four neural branches independently of scaffold warmup."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        for net in (scene.geometry, scene.appearance_sdf, scene.density_bg, scene.radiance_bg):
            for idx, layer in enumerate(net):
                if not isinstance(layer, nn.Linear):
                    continue
                # Generate each layer in order, before any view or anchor draws.
                weights = nn.Linear(layer.in_features, layer.out_features, device="cpu").weight
                layer.bias.zero_()
                if net is not scene.geometry:
                    nn.init.kaiming_uniform_(weights, nonlinearity="relu")
                elif idx == 0:
                    weights.zero_()
                    weights[:, :3].normal_(std=math.sqrt(2/layer.out_features))
                else:
                    weights.normal_(math.sqrt(math.pi/layer.in_features), 1.e-4)
                    layer.bias.fill_(-.8)
                if nn.utils.parametrize.is_parametrized(layer, "weight"):
                    normalized = layer.parametrizations.weight
                    normalized.original1.copy_(weights)
                    normalized.original0.copy_(weights.norm(dim=1, keepdim=True))
                else:
                    layer.weight.copy_(weights)


def sphere_network(channels):
    first = nn.Linear(3 + 16 * channels, 128)
    last = nn.Linear(128, 64)
    with torch.no_grad():
        first.bias.zero_()
        first.weight.zero_()
        first.weight[:, :3].normal_(std=math.sqrt(2 / 128))
        last.bias.fill_(-0.8)
        last.weight.normal_(mean=math.sqrt(math.pi / 128), std=1e-4)
    norm = nn.utils.parametrizations.weight_norm
    return nn.Sequential(norm(first), nn.Softplus(beta=100), norm(last))


def smoothing_weight(step, profile):
    peak, tail = {"tnt": (1.0, 0.05), "stump": (1.0, 0.05), "db": (1.0, 0.04),
                  "mipnerf360": (1.0, 0.04), "dtu": (0.5, 0.01)}[profile]
    return step / 2000 * peak if step <= 2000 else tail


def normal_variation(field, points, normals, epsilon, random_direction=None):
    direction = torch.randn_like(normals) if random_direction is None else random_direction
    tangent = torch.linalg.cross(normals, F.normalize(direction, dim=-1))
    shifted = points + epsilon * tangent
    shifted.requires_grad_(True)
    sdf = field(shifted)[0]
    gradient, = torch.autograd.grad(sdf.sum(), shifted, create_graph=True)
    cosine = (normals * F.normalize(gradient, dim=-1)).sum(-1)
    return torch.acos(cosine.clamp(-1 + 1e-6, 1 - 1e-6)).mean() / math.pi


@torch.no_grad()
def dtu_intervals(origin, rays, radius, hint, sdf_at_hint, count):
    """Sample valid AABB chords. Share stratification within the view."""
    inverse = torch.where(rays.abs() < 1.e-10, torch.full_like(rays, 1.e-10), rays).reciprocal()
    left, right = (-radius-origin)*inverse, (radius-origin)*inverse
    entrance = torch.minimum(left, right).amax(-1).clamp_min(0.)
    exit = torch.maximum(left, right).amin(-1)
    hits = exit > entrance
    background_start = torch.where(hits, exit, .1)
    if hint is not None:
        hits = hits & (hint > entrance) & (hint < exit)
    ids, = torch.where(hits)
    lower, upper = entrance[ids, None], exit[ids, None]

    def strata(lo, hi, size):
        fraction = (torch.arange(size, device=rays.device)+torch.rand(size, device=rays.device))/size
        return lo + (hi-lo)*fraction

    if hint is None:
        t = strata(lower, upper, count)
    else:
        center = hint[ids, None]
        # Both guided bands have a fixed floor set by the first active grid.
        voxel = 2*radius / (32 * ProgressiveGrid.growth**3)
        width = sdf_at_hint(origin + rays[ids]*center)[0].abs()[:, None] * radius

        def band(span):
            return strata(torch.maximum(center-span, lower), torch.minimum(center+span, upper), 64)

        t = torch.cat((band(torch.maximum(3*width, 16*voxel)),
                       band(torch.maximum(width, 8*voxel))), dim=-1).sort(-1).values
    last = torch.ones_like(t[:, :1])*(1.732*2*radius/t.size(1))
    return ids, t, torch.cat((t.diff(dim=1), last), 1), background_start


def dtu_alpha(values, cosine, lengths, sharpness, iteration):
    # Anneal the directional derivative towards the one-sided tangent.
    fraction = min(iteration / 30000, 1.)
    descent = torch.lerp((.5-.5*cosine).relu(), (-cosine).relu(), fraction)
    half_gap = descent * lengths * .5
    inverse = (10 * sharpness).exp().clamp(1.e-6, 1.e6)
    front = ((values + half_gap)*inverse).sigmoid()
    back = ((values - half_gap)*inverse).sigmoid()
    return ((front-back+1.e-5)/(front+1.e-5)).clamp(0., 1.)


def background_grid(device):
    from nerfacc import ContractionType, OccupancyGrid

    bounds = torch.tensor([-.7]*3 + [.7]*3)
    return OccupancyGrid(roi_aabb=bounds, resolution=128,
                         contraction_type=ContractionType.UN_BOUNDED_SPHERE).to(device)


class _DensityActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, log_density):
        density = log_density.exp()
        ctx.save_for_backward(density)
        return density

    @staticmethod
    def backward(ctx, incoming):
        density, = ctx.saved_tensors
        return incoming * density.clamp_max(math.exp(15.))


def _exterior(scene, points):
    # The unbounded exterior contracts into a ball of diameter one.
    p = points / scene.radius
    inv = p.norm(dim=-1, keepdim=True).clamp_min(1.).reciprocal()
    coordinates = .5 + .25*p*inv*(2-inv)
    features = scene.density_bg(scene.encoding_bg(coordinates, 0, background=True))
    z = features[:, 0] - 1.
    return _DensityActivation.apply(z)[:, None], features


def dtu_background(scene, origin, rays, directions, near, step):
    from nerfacc import accumulate_along_rays, ray_marching, render_weight_from_density

    if not hasattr(scene, "occupancy"):
        scene.occupancy = background_grid(rays.device)
    grid = scene.occupancy

    def occupancy(points):
        return _exterior(scene, points)[0] * .01

    def centers(lo, hi, index):
        return origin + rays[index.long()] * ((hi+lo)*.5)

    def density(lo, hi, index):
        return _exterior(scene, centers(lo, hi, index))[0]

    with torch.no_grad():
        grid.every_n_step(step=step, occ_eval_fn=occupancy, occ_thre=.01)
        ids, lo, hi = ray_marching(origin.expand_as(rays).contiguous(), rays.contiguous(),
                                   near_plane=near, far_plane=1000., render_step_size=.01,
                                   grid=grid, sigma_fn=density, stratified=True,
                                   cone_angle=1000.**(1/256)-1.)
    ids = ids.long()
    background = torch.rand(3, device=rays.device)
    if not len(ids):
        return background.expand_as(rays), rays.new_zeros(len(rays)), 0
    sigma, latent = _exterior(scene, centers(lo, hi, ids))
    color = scene.radiance_bg(torch.cat((latent, directions[ids]), dim=-1))
    weights = render_weight_from_density(lo, hi, sigma, ray_indices=ids, n_rays=len(rays))
    accum = accumulate_along_rays(weights, ray_indices=ids, values=F.pad(color, (0, 1), value=1.),
                                  n_rays=len(rays))
    return accum[:, :3] + (1.-accum[:, 3:])*background, accum[:, 3], len(ids)


def dtu_render(scene, origin, rays, hint, samples, step):
    from nerfacc import render_weight_from_alpha
    from ...providers.torch.gaussian.reference import sh_basis

    ids, t, interval, start = dtu_intervals(origin, rays, scene.radius, hint, scene.field, samples)
    if not len(ids):
        raise ValueError("No rays intersect the GSDF foreground interval")
    directions = sh_basis(rays, degree=3)
    bg, opacity_bg, work_bg = dtu_background(scene, origin, rays, directions, start, step)
    # Keep samples rectangular to avoid atomics for segment sums. The NeuS
    # transmittance scan has variable-length chains and uses nerfacc's VJP.
    active = rays[ids, None]
    xyz = (origin + active*t[..., None]).requires_grad_()
    value, features = scene.field(xyz)
    gradient, = torch.autograd.grad(value.sum(), xyz, create_graph=True)
    normal = F.normalize(gradient, dim=-1)
    alpha = dtu_alpha(value, (active*normal).sum(-1), interval, scene.log_sharpness, step)
    seg = torch.arange(len(ids), device=rays.device).repeat_interleave(t.shape[1])
    weights = render_weight_from_alpha(alpha.reshape(-1, 1), ray_indices=seg, n_rays=len(ids)).view_as(t)
    rays_sh = directions[ids, None].expand(-1, t.size(1), -1)
    color = scene.appearance_sdf(torch.cat((features, rays_sh, normal), dim=-1))
    total = weights.sum(-1)
    depth = (weights*t).sum(-1)
    n = F.normalize((weights[..., None]*normal).sum(1), dim=-1)
    rgb = (weights[..., None]*color).sum(1) + (1-total[:, None])*bg[ids]
    full = bg.index_copy(0, ids, rgb)
    valid = torch.index_add(opacity_bg.detach(), 0, ids, total.detach()) > 0
    eikonal = (gradient.norm(dim=-1)-1).square().mean()
    smooth = value.new_zeros(())
    if step:
        scale = 32 * scene.encoding.growth**(scene.encoding.level_count(step)-1)
        smooth = normal_variation(scene.field, xyz, normal, 2*scene.radius/scale)
    return full, valid, ids, depth, n, total, eikonal, smooth, (t.numel()+work_bg)
