"""Trainable MILo mesh state; no trainer, worker, or scheduling loop."""

import torch
from torch import nn

from .milo_mesh import gaussian_pivots, gaussian_pivot_mesh, triangulate_pivots_scipy_cpu_reference
from .milo_supervision import fuse_pivot_tsdf, mesh_interior_labels, sdf_regularizers


class MiloMeshState(nn.Module):
    def __init__(self, *, device="cpu", dtype=torch.float32, paper_geometry=False, native=False, local_support=False):
        super().__init__()
        self.native = native
        self.local_support = local_support
        self.edge_table = None
        self.paper_geometry = paper_geometry
        if paper_geometry:
            self.register_buffer("base_nonzero", torch.empty(0, 9, dtype=torch.bool, device=device))
        self.raw_sdf = nn.Parameter(torch.empty(0, 9, device=device, dtype=dtype))
        self.register_buffer("pivot_ids", torch.empty(0, dtype=torch.long, device=device))
        self.register_buffer("cells", torch.empty(0, 4, dtype=torch.long, device=device))
        self.register_buffer("interior", torch.empty(0, 9, dtype=torch.bool, device=device))
        self.register_buffer("topology_step", torch.tensor(-1, dtype=torch.long, device=device))
        self.register_buffer("interior_step", torch.tensor(-1, dtype=torch.long, device=device))

    @property
    def active(self):
        return bool(len(self.pivot_ids))

    def parameter_group(self):
        return {"params": [self.raw_sdf], "name": "milo_raw_sdf", "lr": .025}

    @staticmethod
    def _check_layout(pivot_ids, raw_sdf, cells):
        if pivot_ids.ndim != 1 or pivot_ids.dtype != torch.long or raw_sdf.shape != (len(pivot_ids), 9):
            raise ValueError("one selected Gaussian index and nine independent raw SDFs required")
        if cells.ndim != 2 or cells.shape[1] != 4 or cells.dtype != torch.long:
            raise ValueError("int64 tetrahedral cells required")
        if (pivot_ids < 0).any():
            raise ValueError("Gaussian pivot indices must be nonnegative")
        if ((cells < 0) | (cells >= raw_sdf.numel())).any():
            raise ValueError("tetrahedral site index outside the saved pivot grid")

    def initialize(self, pivot_ids, raw_sdf, cells, *, step, optimizer=None):
        if self.active:
            raise ValueError("MILo mesh state is already initialized")
        self._check_layout(pivot_ids, raw_sdf, cells)
        if not len(pivot_ids):
            raise ValueError("nonempty pivots required for initialization")
        group = None
        if optimizer is not None:
            matches = [g for g in optimizer.param_groups if g.get("name") == "milo_raw_sdf"]
            if len(matches) != 1 or len(matches[0]["params"]) != 1 or matches[0]["params"][0] is not self.raw_sdf:
                raise ValueError("optimizer must already contain this mesh state's named SDF group")
            group = matches[0]
        old = self.raw_sdf
        self.raw_sdf = nn.Parameter(raw_sdf.detach().to(old).clone())
        if self.paper_geometry:
            self.base_nonzero = self.raw_sdf.detach().ne(0)
        self.pivot_ids = pivot_ids.detach().to(device=old.device).clone()
        self.cells = cells.detach().to(device=old.device).clone()
        self.interior = torch.zeros_like(self.raw_sdf, dtype=torch.bool)
        self.topology_step.fill_(step)
        self.interior_step.fill_(-1)
        if group is not None:
            group["params"][0] = self.raw_sdf
            optimizer.state.pop(old, None)

    def radius_factor(self, total, selected):
        # The public unit cube has corners at +/- 0.5 and is scaled by three
        # Gaussian widths. Subsampling enlarges those widths by the cube root.
        return 1.5 * (total / selected) ** (1 / 3) if self.paper_geometry else 1.

    def forward(self, means, quaternions, log_scales):
        if not self.active:
            raise ValueError("MILo mesh state must be initialized before mesh rendering")
        if self.native:
            from .milo_surface import EdgeTable, supported_mesh
            sites = gaussian_pivots(means, quaternions, log_scales, pivot_ids=self.pivot_ids).reshape(-1, 3)
            if self.edge_table is None:
                self.edge_table = EdgeTable(self.cells, len(sites))
            mesh = self.edge_table.extract(sites, self.raw_sdf.tanh().reshape(-1))
            if self.local_support:
                return supported_mesh(mesh, sites, log_scales[self.pivot_ids])
            return mesh
        return gaussian_pivot_mesh(means, quaternions, log_scales, self.raw_sdf, self.cells,
            pivot_ids=self.pivot_ids, radius_factor=self.radius_factor(len(means), len(self.pivot_ids)),
            filter_large_edges=self.paper_geometry)

    @torch.no_grad()
    def refresh_topology(self, means, quaternions, log_scales, step):
        if not self.active:
            raise ValueError("initialize the mesh state before refreshing topology")
        if not self.refresh_due(step, int(self.topology_step), 500):
            return False
        sites = gaussian_pivots(means, quaternions, log_scales, pivot_ids=self.pivot_ids,
                               radius_factor=self.radius_factor(len(means), len(self.pivot_ids)))
        if self.native:
            from .milo_surface import triangulate
            self.cells = triangulate(sites.reshape(-1, 3))
            self.edge_table = None
        else:
            self.cells = triangulate_pivots_scipy_cpu_reference(sites.reshape(-1, 3))
        self.topology_step.fill_(step)
        return True

    @torch.no_grad()
    def refresh_interior(self, means, quaternions, log_scales, observations, step):
        if not self.active:
            raise ValueError("initialize the mesh state before interior feedback")
        if not self.refresh_due(step, int(self.interior_step), 200):
            return False
        sites = gaussian_pivots(means, quaternions, log_scales, pivot_ids=self.pivot_ids,
                               radius_factor=self.radius_factor(len(means), len(self.pivot_ids)))
        points = sites.reshape(-1, 3)
        field = (fuse_pivot_tsdf(points, observations, 1., binary=True)[0]
                 if self.paper_geometry else mesh_interior_labels(points, observations))
        self.interior = field.reshape_as(self.raw_sdf)
        self.interior_step.fill_(step)
        return True

    def refresh_due(self, step, last, period):
        if self.paper_geometry:
            return last < 0 or (step != last and (step + 1) % period == 0)
        return last < 0 or step - last >= period

    def regularization(self):
        return sdf_regularizers(self.raw_sdf, self.interior)

    def load_state_dict(self, state_dict, strict=True):
        # Normal Trainer restores representation before constructing Adam.
        # A live initialized state cannot silently replace optimizer parameters.
        shape = state_dict["raw_sdf"].shape
        self._check_layout(state_dict["pivot_ids"], state_dict["raw_sdf"], state_dict["cells"])
        if self.active and self.raw_sdf.shape != shape:
            raise ValueError("restore a differently sized mesh into a fresh state before constructing Adam")
        if self.raw_sdf.shape != shape:
            self.raw_sdf = nn.Parameter(torch.empty(shape, device=self.raw_sdf.device, dtype=self.raw_sdf.dtype))
        # Retriangulation can change cell count even with the same SDF and Adam group.
        buffers = ("pivot_ids", "cells", "interior", "base_nonzero") if self.paper_geometry else ("pivot_ids", "cells", "interior")
        for name in buffers:
            old = getattr(self, name)
            if old.shape != state_dict[name].shape:
                setattr(self, name, old.new_empty(state_dict[name].shape))
        self.edge_table = None
        return super().load_state_dict(state_dict, strict=strict)
