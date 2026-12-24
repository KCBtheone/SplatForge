"""DTU GOF native level sets using five support rays per training pixel."""
from functools import lru_cache
from itertools import product
import os
from pathlib import Path

import numpy as np
import torch

from ...._paths import output_path
from ....mesh.io import write_mesh
from .gof_raster import filtered, members, prepare
from .reference import rotation_matrix


@lru_cache(maxsize=2)
def extension(part):
    from torch.utils.cpp_extension import load

    if part not in ("field", "cells"):
        raise ValueError("Invalid GOF extraction phase")
    root = os.environ.get("TORCH_EXTENSIONS_DIR")
    if not root:
        raise RuntimeError("Set TORCH_EXTENSIONS_DIR before GOF export")
    build = output_path(Path(root) / ("gof_field_votes" if part == "field" else "gof_cells"))
    build.mkdir(parents=True, exist_ok=True)
    cpu = part == "cells"
    source = Path(__file__).with_name("gof_cells.cpp" if cpu else "gof_field.cu")
    return load(
        name=f"sf_gof_{part}", sources=[str(source)], build_directory=str(build),
        extra_cflags=["-O2", "-g0", "-frounding-math"] if cpu else ["-O3"],
        extra_ldflags=["-lgmp", "-lmpfr"] if cpu else [],
        extra_cuda_cflags=["-O3"],
    )


def samples(means, quats, scales, cameras):
    """Eight rotated corners at three filtered sigmas, plus the centre."""
    directions = means.new_tensor(list(product((-3., 3.), repeat=3)))
    vertices = []
    for m, q, s in zip(means.split(65536), quats.split(65536), scales.split(65536)):
        axes = rotation_matrix(q) * s[:, None, :]
        vertices.append(((axes @ directions.T).transpose(1, 2) + m[:, None]).reshape(-1, 3))
    points = torch.cat([*vertices, means])
    keep = torch.zeros(len(points), device=points.device, dtype=torch.bool)
    for camera in cameras:
        xyz = points @ camera.world_to_camera[:3, :3].T + camera.world_to_camera[:3, 3]
        x, y, z = xyz.unbind(1)
        u = x * camera.K[0, 0] + z * (camera.width / 2)
        v = y * camera.K[1, 1] + z * (camera.height / 2)
        keep |= ((z >= .02) & (z <= 1e6) & (u >= 0) & (u <= z * (camera.width-1))
                 & (v >= 0) & (v <= z * (camera.height-1)))
    return points[keep].contiguous()


def camera_support(camera, scene):
    coords, quat, scales, opacity = scene
    rows, _, _, boxes = prepare(coords, quat, scales, opacity, torch.zeros_like(coords), camera)
    w, h = camera.width, camera.height
    offsets, ids = members(rows, boxes, w, h)
    focal = camera.K.diagonal()[:2].contiguous()
    starts, labels = extension("field").support(rows, offsets, ids, focal, w, h)
    # Keep only one camera's working set resident on the GPU.
    return (camera.world_to_camera.contiguous(), focal, w, h,
            rows.cpu(), starts.cpu(), labels.cpu())


def evaluate(xyz, cameras):
    # Outside a particular frustum the transmittance vote for that view is
    # zero. Take its maximum over views, i.e. one minus minimum opacity.
    value = xyz.new_zeros(len(xyz))
    api = extension("field")
    for pose, focal, w, h, packed, first, ids in cameras:
        api.evaluate(xyz, pose, focal, w, h, packed.to(xyz.device), first.to(xyz.device),
                     ids.to(xyz.device), value)
    if not torch.isfinite(value).all():
        raise FloatingPointError("Non-finite GOF field")
    return value


def crossing_edges(cells, values):
    """Represent each crossing by one index shared by neighbouring tetrahedra.

    Group the local vertices by sign. One isolated vertex gives a triangle,
    two on each side give a quad with the same corner ordering in all cells.
    """
    edges, orientation = [], []
    for block in np.array_split(cells, max(1, (len(cells)+249999)//250000)):
        outside = values[block] > .5
        group = np.take_along_axis(block, np.argsort(outside, axis=1, kind="stable"), axis=1)
        size = outside.sum(1)
        for count in (1, 2, 3):
            tet = group[size == count]
            if not len(tet):
                continue
            if count == 2:
                pairs = [[[0, 2], [0, 3], [1, 2]], [[0, 3], [1, 3], [1, 2]]]
            elif count == 1:
                pairs = [[[0, 3], [1, 3], [2, 3]]]
            else:
                pairs = [[[0, 1], [0, 2], [0, 3]]]
            for tri in pairs:
                edges.append(tet[:, tri])
                orientation.append(tet[:, [0, 3]])
    if not edges:
        raise ValueError("No GOF level-set crossings")
    endpoints = np.concatenate(edges, axis=0).reshape(-1, 2)
    endpoints.sort(axis=1)
    # A single sortable integer per edge avoids lexicographic record sorting.
    base = len(values)
    keys = endpoints[:, 0].astype(np.int64) * base + endpoints[:, 1]
    unique, indices = np.unique(keys, return_inverse=True)
    edge = np.stack(divmod(unique, base), axis=1)
    return edge, indices.reshape(-1, 3).astype(np.int32), np.concatenate(orientation)


def extract_surface(points, cells, values, query):
    pairs, faces, witnesses = crossing_edges(cells, values.cpu().numpy())
    pair = torch.as_tensor(pairs, device=points.device)
    a, b = pair.unbind(1)
    lo, hi = points[a], points[b]
    sign = values[a] > .5
    for _ in range(8):
        mid = (lo+hi) * .5
        same = ((query(mid) > .5) == sign)[:, None]
        lo = torch.where(same, mid, lo)
        hi = torch.where(same, hi, mid)
    vertices = ((lo + hi) * .5).cpu().numpy()
    xyz = points.cpu().numpy()
    for i in range(0, len(faces), 250000):
        face = faces[i:i+250000]
        witness = witnesses[i:i+250000]
        outward = xyz[witness[:, 1]] - xyz[witness[:, 0]]
        v0, v1, v2 = (vertices[idx] for idx in face.T)
        flip = (np.cross(v1-v0, v2-v0) * outward).sum(1) < 0
        face[flip] = face[flip, ::-1]
    return vertices, faces


@torch.no_grad()
def export(pipeline, path, config):
    if (config.level != .5 or config.binary_steps != 8 or config.tetra_extent != 3
            or config.max_gaussians is not None or config.seed_opacity_min != 0):
        raise ValueError("GOF DTU extraction uses all seeds, extent 3, level 0.5 and eight refinements")
    m = pipeline.model
    scales, opacity = filtered(m.scales, m.opacities, pipeline.renderer.sigma)
    scene = m.means, m.quats, scales, opacity
    grid = samples(m.means, m.quats, scales, pipeline.cameras)
    print("GOF sampling points", len(grid), flush=True)
    views = [camera_support(c, scene) for c in pipeline.cameras]
    def field(x):
        return evaluate(x, views)
    vals = field(grid)
    if not bool((vals > .5).any() and (vals < .5).any()):
        raise ValueError("GOF support does not span the iso-level")
    cells = extension("cells").boundary(grid.cpu().numpy(), vals.cpu().numpy(), .5)
    print("GOF crossing cells", len(cells), flush=True)
    vertices, faces = extract_surface(grid, cells, vals, field)
    write_mesh(path, vertices, faces)
    return dict(exporter="gof-dtu", vertices=len(vertices), faces=len(faces), grid_vertices=len(grid),
                crossing_cells=len(cells), seed_gaussians=m.count, training_views=len(views),
                binary_steps=8, level=.5, path=str(path))
