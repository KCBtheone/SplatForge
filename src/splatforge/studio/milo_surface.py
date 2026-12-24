"""MILo's shared-edge zero level set and differentiable depth rasterization."""
from functools import lru_cache
import os
from pathlib import Path

import torch

from .._paths import output_path
from .milo_mesh import _EDGES, _FACES, PivotMesh
from .milo_raster import MeshRender, camera_vertices


@lru_cache(maxsize=2)
def extension(part):
    from torch.utils.cpp_extension import load

    if part not in ("cells", "surface"):
        raise ValueError("Unknown MILo mesh module")
    directory = output_path(Path(os.environ["TORCH_EXTENSIONS_DIR"]) / f"milo_{part}")
    directory.mkdir(parents=True, exist_ok=True)
    host = part == "cells"
    source = (Path(__file__).parents[1] / "providers/torch/gaussian" /
              ("milo_cells.cpp" if host else "milo_surface.cu"))
    return load(name=f"sf_milo_{part}", sources=[str(source)], build_directory=str(directory),
                extra_cflags=["-O2", "-g0", "-frounding-math"] if host else ["-O3"],
                extra_ldflags=["-lgmp", "-lmpfr"] if host else [],
                extra_cuda_cflags=["-O3"])


@torch.no_grad()
def triangulate(points):
    if points.dtype != torch.float32 or not torch.isfinite(points).all():
        raise ValueError("MILo CGAL triangulation requires finite float32 positions")
    cells = extension("cells").delaunay(points.detach().cpu().contiguous().numpy())
    return torch.from_numpy(cells).to(device=points.device, dtype=torch.long)


class _March(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, sdf, cells, edges, lookup, cases):
        v, f, crossing = extension("surface").march(points, sdf, cells, edges, lookup, cases)
        ctx.mark_non_differentiable(f, crossing)
        ctx.save_for_backward(points, sdf, crossing)
        return v, f, crossing

    @staticmethod
    def backward(ctx, gradient, _df, _di):
        points, sdf, pairs = ctx.saved_tensors
        dp, ds = extension("surface").interpolate_backward(points, sdf, pairs, gradient.contiguous())
        return dp, ds, None, None, None, None


class EdgeTable:
    """Cache only incidence for a Delaunay complex. Signs and positions remain live."""
    @torch.no_grad()
    def __init__(self, cells, n_sites):
        if cells.ndim != 2 or cells.shape[1] != 4 or not len(cells):
            raise ValueError("Non-empty MILo tetrahedra required")
        if (cells.min() < 0 or cells.max() >= n_sites or n_sites >= 2**31
                or cells.numel()*2 >= 2**31):
            raise ValueError("Invalid or oversized MILo incidence")
        # Pack a pair of site indices into one scalar key. Sorting happens
        # only on topology changes and after loading a checkpoint.
        self.cells = cells.int().contiguous()
        keys = cells.new_empty((len(cells), 6), dtype=torch.long)
        for k, (i, j) in enumerate(_EDGES):
            a, b = cells[:, i], cells[:, j]
            keys[:, k] = torch.minimum(a, b).long()*n_sites + torch.maximum(a, b)
        unique, inverse = torch.unique(keys.reshape(-1), sorted=True, return_inverse=True)
        self.lookup = inverse.int().reshape(-1, 6)
        self.edges = torch.stack((unique//n_sites, unique % n_sites), 1).int()
        self.cases = self.cells.new_tensor(_FACES)
        self.n_sites = n_sites

    def extract(self, points, sdf):
        if sdf.shape != (self.n_sites,) or points.shape != (self.n_sites, 3):
            raise ValueError("Stale MILo topology")
        return PivotMesh(*_March.apply(points.contiguous(), sdf.contiguous(), self.cells,
                                       self.edges, self.lookup, self.cases))


@torch.no_grad()
def supported_faces(mesh, sites, log_scales):
    """Use the circumscribed radius of each local pivot box in scene units."""
    radius = torch.linalg.vector_norm(log_scales.exp(), dim=1)
    i, j = mesh.source_edges.unbind(1)
    a, b = i // 9, j // 9
    span2 = (sites[i] - sites[j]).square().sum(1)
    supported = (a == b) | (span2 <= (radius[a] + radius[b]).square())
    return supported[mesh.faces].all(1)


def supported_mesh(mesh, sites, log_scales):
    """Discrete membership, with the full VJP for surviving intersections."""
    with torch.no_grad():
        faces = mesh.faces[supported_faces(mesh, sites, log_scales)]
        used = torch.zeros(len(mesh.vertices), device=sites.device, dtype=torch.bool)
        used[faces] = True
        indices = used.nonzero().flatten()
        ids = used.cumsum(0, dtype=faces.dtype) - 1
    return PivotMesh(mesh.vertices[indices], ids[faces], mesh.source_edges[indices])


class _Raster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, view, faces, intrinsics, shape):
        output, ids, zbuf, boundaries = extension("surface").render(view, faces, intrinsics, *shape)
        ctx.save_for_backward(view, faces, intrinsics, zbuf, boundaries)
        ctx.mark_non_differentiable(ids)
        ctx.shape = shape
        return output, ids

    @staticmethod
    def backward(ctx, gradient, _ids):
        view, faces, intrinsics, zbuf, boundaries = ctx.saved_tensors
        dv = extension("surface").render_backward(view, faces, intrinsics, *ctx.shape,
                                                   zbuf, boundaries, gradient.contiguous())
        return dv, None, None, None


class EdgeMeshRenderer:
    """Perspective z buffer with a differentiable one-pixel filter at visible edges."""
    backend = "cuda-edge-aa"

    def __init__(self, near, far):
        self.near, self.far = near, far

    def render(self, mesh, camera):
        view = camera_vertices(mesh.vertices, camera).contiguous()
        if not len(mesh.faces):
            raise ValueError("Empty MILo optimized surface")
        shape = camera.width, camera.height, self.near, self.far
        image, ids = _Raster.apply(view, mesh.faces.int().contiguous(), camera.K.contiguous(), shape)
        return MeshRender(image[..., :1], image[..., 1:], ids >= 0, ids)
