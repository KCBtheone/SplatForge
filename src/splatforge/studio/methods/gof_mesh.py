"""GOF sample visibility and opacity integrated up to a point in each view."""

from dataclasses import replace

import torch
import torch.nn.functional as F

from ...providers.torch.gaussian.reference import rotation_matrix
from ..renderers import gof_screen_support, project_geometry
from ..vcr_renderer import centred_intrinsic
from .stochastic_mesh import pivots


@torch.no_grad()
def export_mesh(pipeline, path, config):
    from ...mesh.io import write_mesh
    from ...mesh.tetrahedra import marching_tetrahedra, triangulate

    scene = pipeline.gaussian_view()
    cameras = pipeline.filter_cameras
    points, scales, seeds = camera_pivots(scene, cameras, config)
    coordinates = points.cpu().numpy()
    cells = triangulate(coordinates)
    query = GOFField(scene, cameras, pipeline.config, pipeline.ops)

    def evaluate(samples):
        return (
            query(torch.as_tensor(samples, device=points.device, dtype=points.dtype))
            .cpu()
            .numpy()
        )

    vertices, faces = marching_tetrahedra(
        coordinates,
        cells,
        evaluate(coordinates),
        evaluate,
        level=config.level,
        binary_steps=config.binary_steps,
        inside_greater=True,
        gof_profile=True,
        edge_scales=scales.cpu().numpy() if config.filter_mesh else None,
    )
    if not len(faces):
        raise ValueError("GOF level set has no supported triangles")
    write_mesh(path, vertices, faces)
    return {
        "exporter": "gof",
        "vertices": len(vertices),
        "faces": len(faces),
        "grid_vertices": len(coordinates),
        "tetrahedra": len(cells),
        "seed_gaussians": seeds,
        "level": config.level,
        "binary_steps": config.binary_steps,
        "training_views": len(cameras),
        "filter_mesh": config.filter_mesh,
        "path": str(path),
    }


def camera_pivots(scene, cameras, config):
    points, radii, count = pivots(scene, "gof", config)
    w, h = cameras[0].width, cameras[0].height
    seen = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    for camera in cameras:
        view = camera.world_to_camera.to(points)
        local = points @ view[:3, :3].T + view[:3, 3]
        z = local[:, 2]
        uv = local[:, :2] / z[:, None].clamp_min(1e-8) * camera.K.diag()[:2].to(points)
        uv = uv + uv.new_tensor([w / 2, h / 2])
        seen |= (
            (z >= config.frustum_near)
            & (z <= config.frustum_far)
            & (uv >= 0).all(1)
            & (uv <= uv.new_tensor([w - 1, h - 1])).all(1)
        )
    return points[seen], radii[seen], count


def ray_response(rays, axis, origin, opacity, limit=None):
    v = torch.einsum("pd,ndj->pnj", rays, axis)
    peak = -(origin * v).sum(-1) / v.square().sum(-1).clamp_min(1e-20)
    t = peak if limit is None else torch.minimum(peak, limit[:, None])
    residual = origin + t[..., None] * v
    alpha = (opacity * (-0.5 * residual.square().sum(-1)).exp()).clamp_max(0.99)
    active = alpha >= 1 / 255
    if limit is None:
        active &= peak > 0.2
    return torch.where(active, alpha, 0)


def accepted_footprints(alpha, before):
    # Each pixel center and corner independently skips a contribution that
    # would cross the transmittance cutoff. Later, weaker hits may still fit.
    trajectory = before[..., None] * (1 - alpha).cumprod(-1)
    if (trajectory[..., -1] >= 1e-4).all():
        return alpha.any(dim=1), trajectory[..., -1]
    used = []
    for value in alpha.unbind(-1):
        proposed = before * (1 - value)
        allowed = proposed >= 1e-4
        used.append(((value > 0) & allowed).any(1))
        before = torch.where(allowed, proposed, before)
    return torch.stack(used, dim=-1), before


class GOFField:
    def __init__(self, scene, cameras, config, ops):
        self.scene, self.config, self.ops = scene, config, ops
        self.cameras = [
            replace(
                camera,
                K=centred_intrinsic(camera).to(scene.means),
                world_to_camera=camera.world_to_camera.to(scene.means),
            )
            for camera in cameras
        ]

    @torch.no_grad()
    def __call__(self, points):
        output = torch.ones_like(points[:, 0])
        for camera in self.cameras:
            self.accumulate_view(points, output, camera)
        return output

    def accumulate_view(self, points, minimum, camera):
        scene = self.scene
        means, _, _, jacobian, centers, _, _ = project_geometry(
            scene, camera, self.ops, self.config.render.eps2d, 0.2
        )
        basis = camera.world_to_camera[:3, :3] @ rotation_matrix(scene.quats)
        projected_axes = (jacobian @ basis) * scene.scales[:, None, :]
        radius, factor = gof_screen_support(projected_axes, self.config.render.eps2d)
        # Use the same regularized ray precision as the GOF training pass.
        axis = basis * (scene.scales.square() + 1.e-7).rsqrt()[:, None, :]
        origin = -(means[:, None, :] @ axis).squeeze(1)
        opacity = factor * scene.opacities
        lo = torch.trunc((centers - 0.5 - radius[:, None]) / 16)
        hi = torch.trunc((centers - 0.5 + radius[:, None] + 15) / 16)
        focal = camera.K.diag()[:2]
        principal = camera.K[:2, 2]
        xyz = points @ camera.world_to_camera[:3, :3].T + camera.world_to_camera[:3, 3]
        z = xyz[:, 2]
        uv = xyz[:, :2] * focal / (z[:, None] + 1e-7) + principal
        inside = (
            (z > 0.2)
            & (uv >= 0).all(1)
            & (uv < uv.new_tensor([camera.width, camera.height])).all(1)
        )
        ids = inside.nonzero().flatten()
        if not len(ids):
            return
        tiles = uv[ids].floor().long() // 16
        columns = (camera.width + 15) // 16
        keys = tiles[:, 1] * columns + tiles[:, 0]
        permutation = keys.argsort()
        keys, counts = keys[permutation].unique_consecutive(return_counts=True)
        base = 0
        for tile_id, count in zip(keys.tolist(), counts.tolist()):
            tile = lo.new_tensor([tile_id % columns, tile_id // columns])
            active = (
                ((means[:, 2] > 0.2) & (lo <= tile).all(1) & (hi > tile).all(1))
                .nonzero()
                .flatten()
            )
            active = active[means[active, 2].argsort(stable=True)]
            queries = ids[permutation[base : base + count]]
            base += count
            for part in queries.split(self.config.export.query_chunk):
                exact = F.pad((uv[part] - principal) / focal, (0, 1), value=1.0)
                pixel = uv[part].floor()
                samples = pixel[:, None] + pixel.new_tensor(
                    [[0.5, 0.5], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
                )
                probes = F.pad((samples - principal) / focal, (0, 1), value=1.0)
                before = points.new_ones((len(part), 5))
                remain = points.new_ones(len(part))
                contributions = torch.zeros_like(remain, dtype=torch.long)
                for group in active.split(self.config.export.gaussian_chunk):
                    if not len(group):
                        continue
                    footprints = ray_response(
                        probes.flatten(0, 1), axis[group], origin[group], opacity[group]
                    )
                    used, before = accepted_footprints(
                        footprints.reshape(len(part), 5, -1), before
                    )
                    cumulative = used.long().cumsum(1) + contributions[:, None]
                    contributions = cumulative[:, -1]
                    used &= cumulative <= 1024
                    response = ray_response(
                        exact, axis[group], origin[group], opacity[group], z[part]
                    )
                    remain *= (1 - torch.where(used, response, 0)).prod(1)
                minimum[part] = torch.minimum(minimum[part], 1 - remain)
