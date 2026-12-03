"""Tetrahedral isosurface of the learned stochastic transmittance field."""

import numpy as np
import torch
from itertools import product
from torch.nn.functional import normalize

from ...mesh.io import write_mesh
from ...mesh.tetrahedra import marching_tetrahedra, triangulate
from ...providers.torch.gaussian.reference import rotation_matrix
from ..exporters import gaussian_grid
from .surface_rays import conditional_gaussians, conditional_ray, vacancy


def frustum_points(points, camera, near, far):
    pos = points @ camera.world_to_camera[:3, :3].T + camera.world_to_camera[:3, 3]
    image = pos @ camera.K.T
    uv = image[:, :2] / pos[:, 2:].clamp_min(1e-8)
    valid = (
        (pos[:, 2] > near)
        & (pos[:, 2] < far)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < camera.width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < camera.height)
    )
    return pos, valid


def observed_cells(vertices, cells, cameras, near, far):
    # The camera frustum is convex. If a complete tetrahedron lies inside
    # one measured frustum, all coordinates used for bisection do as well.
    keep = np.zeros(len(cells), dtype=bool)
    for camera in cameras:
        visible = frustum_points(vertices, camera, near, far)[1].cpu().numpy()
        keep |= visible[cells].all(1)
    return cells[keep]


def pivots(fields, mode, config):
    selected = fields.opacities >= config.seed_opacity_min if mode == "gof" else fields.opacities > config.seed_opacity_min
    choose = torch.where(selected)[0]
    if config.max_gaussians is not None and len(choose) > config.max_gaussians:
        choose = choose[fields.opacities[choose].argsort(descending=True)[:config.max_gaussians]]
    if not len(choose):
        raise ValueError("No stochastic Gaussian passes the mesh seed opacity threshold")
    width, center = fields.scales[choose], fields.means[choose]
    extent = config.tetra_extent
    corners = width.new_tensor(list(product((-1, 1), repeat=3)))
    if mode == "gggs":
        axes = torch.eye(3, device=width.device, dtype=width.dtype)
        offsets = torch.cat((corners * .5, axes, -axes)) * extent
    else:
        offsets = corners * extent
    basis = rotation_matrix(fields.quats[choose])
    boundary = (width[:, None] * offsets) @ basis.transpose(1, 2) + center[:, None]
    points = torch.cat((boundary.reshape(-1, 3), center))
    radius = width.amax(1) * extent
    radii = torch.cat((radius.repeat_interleave(len(offsets)), radius))
    return points, radii, len(choose)


def largest_clusters(vertices, faces, minimum):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if not len(faces):
        return vertices[:0], faces
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, edge_ids = np.unique(edges, axis=0, return_inverse=True)
    face_ids = np.repeat(np.arange(len(faces)), 3)
    incidence = coo_matrix((np.ones(len(edges), dtype=bool), (face_ids, edge_ids))).tocsr()
    _, labels = connected_components(incidence @ incidence.T, directed=False)
    counts = np.bincount(labels)
    keep = counts[labels] >= max(int(minimum), counts.max())
    vertex_ids, remap = np.unique(faces[keep], return_inverse=True)
    return vertices[vertex_ids], remap.reshape(-1, 3)


def mesh_visibility(points, camera, mode, near, far, mask=None, *, integration=False):
    view = camera.world_to_camera
    pos = points @ view[:3, :3].T + view[:3, 3]
    principal = pos.new_tensor([camera.width, camera.height]) / 2
    if mode == "gggs":
        principal = principal - .5
    uv = pos[:, :2] / pos[:, 2:].clamp_min(1e-8) * camera.K.diag()[:2] + principal
    edge = pos.new_tensor([camera.width - 1, camera.height - 1])
    valid = (pos[:, 2] >= near) & (pos[:, 2] <= far) & ((uv >= 0) & (uv <= edge)).all(1)
    if mode == "sof" and integration:
        # Seed selection uses meshing near/far. The separate raster query
        # uses the renderer near plane and covers the final pixel interval.
        valid = (pos[:, 2] > .2) & ((uv >= 0) & (uv < edge + 1)).all(1)
    elif mode == "gggs":
        valid &= pos[:, 2] > .2
    if mask is not None:
        # The author projects normalized camera coordinates into an
        # align_corners=True mask grid (pixel-center intrinsics).
        grid = ((2 * uv + 1) / (edge + 1) - 1).reshape(1, -1, 1, 2)
        values = torch.nn.functional.grid_sample(mask.permute(2, 0, 1)[None], grid,
                                                 align_corners=True)
        valid &= values.reshape(-1) > .5
    return pos, valid


class StochasticMesh:
    @torch.no_grad()
    def export(self, pipeline, path, config):
        model, mode = pipeline.model, pipeline.method.name
        fields = pipeline.gaussian_view() if hasattr(pipeline, "gaussian_view") else model
        rotation = rotation_matrix(model.quats)
        author = getattr(pipeline.config.render, "behavior", "preview") == "author"
        cameras = [pipeline.data.frames[i].camera.to(model.device) for i in pipeline.data.train_indices]
        masks = [None] * len(cameras)
        near, far = pipeline.config.render.near, pipeline.config.render.far
        if author:
            if mode == "sof" and getattr(pipeline, "filter_sigma", None) is not None:
                from ...integrations.radegs_filter3d import convolve_fields
                from .stochastic_filter import training_sigma

                sigma = training_sigma(model.means, pipeline.filter_cameras, mode)
                fields.scales, fields.opacities = convolve_fields(model.scales, model.opacities, sigma)
            # GGGS returns a visibility mask per vertex. It can be supported
            # by different training views at the four corners of a cell.
            if mode == "gggs":
                cameras = []
                for index, i in enumerate(pipeline.data.train_indices):
                    entry = pipeline.data.sample(i, model.device)
                    cameras.append(entry["camera"])
                    masks[index] = entry["mask"] if (entry["mask"] < 1).any() else None
            near, far = (.02, config.depth_max) if mode == "sof" else (.2, float("inf"))
            grid, radii, seeds = pivots(fields, mode, config)
            seen = torch.zeros(len(grid), dtype=torch.bool, device=grid.device)
            for camera, mask in zip(cameras, masks):
                seen |= mesh_visibility(grid, camera, mode, near, far, mask)[1]
            if mode == "sof":
                grid, radii = grid[seen], radii[seen]
            vertices = grid.cpu().numpy()
            cells = triangulate(vertices)
            if mode == "gggs":
                cells = cells[seen.cpu().numpy()[cells].all(1)]
        else:
            vertices, cells, seeds = gaussian_grid(fields, config)
            grid = torch.as_tensor(vertices, device=model.device, dtype=model.means.dtype)
            cells = observed_cells(grid, cells, cameras, near, far)
        if not len(cells):
            raise ValueError("No surface cells in the observed camera frusta")

        def field(xyz):
            rows = []
            for batch in torch.as_tensor(
                xyz, device=model.device, dtype=model.means.dtype
            ).split(config.query_chunk):
                occupancies = []
                for camera, mask in zip(cameras, masks):
                    if author:
                        pos, valid = mesh_visibility(batch, camera, mode, near, far, mask, integration=True)
                    else:
                        pos, valid = frustum_points(batch, camera, near, far)
                    ray = batch - camera.origin
                    distance = ray.norm(dim=-1, keepdim=True)
                    ray = normalize(ray, dim=-1)
                    log_t = torch.zeros_like(distance[:, 0])
                    camera_rotation = camera.world_to_camera[:3, :3]
                    centers_all = model.means @ camera_rotation.T + camera.world_to_camera[:3, 3]
                    order = centers_all[:, 2].argsort(stable=True) if author and mode == "gggs" else None
                    remaining = torch.ones_like(distance)
                    for start in range(0, model.count, config.gaussian_chunk):
                        ids = slice(start, start + config.gaussian_chunk)
                        if order is not None:
                            ids = order[ids]
                        if mode == "gggs":
                            centers = centers_all[ids]
                            parameters = conditional_gaussians(
                                centers,
                                camera_rotation @ rotation[ids],
                                fields.scales[ids],
                                near,
                            )
                            directions = pos / pos[:, 2:].clamp_min(1e-8)
                            cost, peak, prec, _ = conditional_ray(
                                directions, parameters
                            )
                            coordinate = pos[:, 2:]
                            active = (
                                (centers[:, 2] > near) & (peak > near) & (peak < far)
                            )
                            if author:
                                active = centers[:, 2] > .2
                        else:
                            basis = rotation[ids] / fields.scales[ids, None, :]
                            v = torch.einsum("pi,nij->pnj", ray, basis)
                            o = torch.einsum(
                                "ni,nij->nj", camera.origin - model.means[ids], basis
                            )
                            prec = v.square().sum(-1).clamp_min(1e-12)
                            peak = -(v * o).sum(-1) / prec
                            cost = (o + peak[..., None] * v).square().sum(-1)
                            coordinate = distance
                            peak_z = peak * (pos[:, 2:] / distance.clamp_min(1e-8))
                            active = (peak_z > near) & (peak_z < far)
                            if author:
                                # SOF thresholds each solid at the query location, before blending.
                                cost = (o + torch.minimum(peak, distance)[..., None] * v).square().sum(-1)
                                active = centers_all[ids, 2] > .2
                        alpha = (fields.opacities[ids] * (-0.5 * cost).exp()).clamp(
                            max=0.99
                        )
                        alpha = torch.where(active & (alpha >= 1 / 255), alpha, 0.0)
                        if author and mode == "gggs":
                            next_t = remaining * (1 - alpha).cumprod(-1)
                            alpha = torch.where(next_t >= 1e-4, alpha, 0.)
                            remaining = next_t[:, -1:]
                        if author and mode == "sof":
                            log_t += torch.log1p(-alpha).sum(-1)
                        else:
                            log_t += vacancy(coordinate, peak, prec, alpha, mode).log().sum(-1)
                    occupancies.append(torch.where(valid, -log_t.expm1(), 1.0))
                rows.append(torch.stack(occupancies).amin(0).cpu().numpy())
            return np.concatenate(rows)

        values = field(vertices)
        verts, faces = marching_tetrahedra(
            vertices,
            cells,
            values,
            field,
            level=config.level,
            binary_steps=config.binary_steps,
            inside_greater=True,
            edge_scales=radii.cpu().numpy() if author and mode == "gggs" else None,
        )
        if author and mode == "gggs":
            verts, faces = largest_clusters(verts, faces, config.min_component_faces)
        if not len(faces):
            raise ValueError(f"No {mode} faces remain at opacity level {config.level} after mesh filtering")
        write_mesh(path, verts, faces)
        return {
            "exporter": mode,
            "path": str(path),
            "vertices": len(verts),
            "faces": len(faces),
            "seed_gaussians": seeds,
            "level": config.level,
        }
