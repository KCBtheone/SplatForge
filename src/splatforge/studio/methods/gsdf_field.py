"""Native foreground grid, sphere-initialized SDF and tangent-normal regularizer."""

import math
from itertools import product

import torch
from torch import nn
import torch.nn.functional as F


class ProgressiveGrid(nn.Module):
    levels = 16
    growth = 1.3195079107728942

    def __init__(self, profile, log2_size):
        super().__init__()
        self.channels, self.start_level = (2, 4) if profile == "dtu" else (4, 8)
        self.scales = [32 * self.growth**i - 1 for i in range(self.levels)]
        self.resolutions = [math.ceil(s) + 1 for s in self.scales]
        self.tables = nn.ParameterList()
        for resolution in self.resolutions:
            entries = min(2**log2_size, 8 * math.ceil(resolution**3 / 8))
            self.tables.append(nn.Parameter(torch.empty(entries, self.channels).uniform_(-1e-4, 1e-4)))
        self.register_buffer("corners", torch.tensor(list(product((0, 1), repeat=3))), persistent=False)

    def level_count(self, step):
        return min(self.levels, self.start_level + max(step - 5000, 0) // 2000)

    def forward(self, x, step):
        count = self.level_count(step)
        result = [2 * x - 1]
        for i in range(count):
            table = self.tables[i]
            position = x * self.scales[i] + 0.5
            base = position.floor()
            fraction = (position - base).unsqueeze(-2)
            corners = self.corners + base.long().unsqueeze(-2)
            a, b, c = corners.unbind(-1)
            r = self.resolutions[i]
            if r**3 <= len(table):
                address = a + r * (b + r * c)
            else:
                address = a ^ (b * 2654435761) ^ (c * 805459861)
            # TCNN indexes unsigned 32-bit lattice coordinates, including for
            # samples that fall just outside the foreground bounding box.
            address = (address & 0xffffffff) % len(table)
            weights = torch.where(self.corners.bool(), fraction, 1 - fraction).prod(-1)
            result.append((weights.unsqueeze(-1) * table[address]).sum(-2))
        if count < self.levels:
            result.append(x.new_zeros(*x.shape[:-1], self.channels * (self.levels - count)))
        return torch.cat(result, dim=-1)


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
