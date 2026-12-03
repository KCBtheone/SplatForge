import ast
import os
import runpy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from splatforge.gaussian import SurfaceOperators
from splatforge.studio.cameras import Camera
from splatforge.studio.methods import methods
from splatforge.studio.renderers import GaussianView


def upstream_geometry(path):
    """Load the unmodified geometry methods without starting the upstream trainer."""
    from einops import einsum
    import trimesh

    scope = dict(torch=torch, trimesh=trimesh, einsum=einsum, List=list, Camera=Camera)
    required = {
        "build_rotation",
        "get_frustum_mask",
        "get_tetra_points",
        "compute_3D_filter",
    }
    for filename in ("utils/general_utils.py", "scene/gaussian_model.py"):
        source = Path(path, filename)
        nodes = [
            node
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
            if isinstance(node, ast.FunctionDef) and node.name in required
        ]
        exec(
            compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope
        )
    return scope


@pytest.mark.parametrize(
    "check_mesh", [False, True], ids=["pivot-opacity", "refined-mesh"]
)
def test_gof_pivots_and_field_against_cuda(check_mesh, tmp_path):
    if os.environ.get("SPLATFORGE_REFERENCE_METHOD") != "gof":
        pytest.skip("Requires the compiled GOF CUDA integrator")
    import diff_gaussian_rasterization as ext
    from splatforge.studio.methods.gof_mesh import GOFField, camera_pivots

    def tensor(values):
        return torch.tensor(values, dtype=torch.float32, device="cuda")

    w, h, fx, fy = 31, 19, 28.0, 25.0
    k = tensor([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]])
    camera = Camera(k, torch.eye(4, device="cuda"), w, h)
    shifted = camera.world_to_camera.clone()
    shifted[0, 3] = -0.42
    cameras = [camera, replace(camera, world_to_camera=shifted)]
    means = tensor([[0, 0, 2], [0.18, -0.05, 2.18], [0.7, 0.05, 2.0], [16.0, 0, 3.0]])
    scales = tensor(
        [[0.31, 0.35, 0.16], [0.22, 0.29, 0.2], [0.012, 0.013, 0.012], [0.2, 0.2, 0.2]]
    )
    rot = torch.nn.functional.normalize(
        tensor(
            [
                [1, 0.04, 0.06, 0.01],
                [0.98, -0.07, 0.1, 0.09],
                [1, 0, 0, 0],
                [1, 0, 0, 0],
            ]
        ),
        dim=-1,
    )
    scene = GaussianView(
        means,
        rot,
        scales,
        tensor([0.85, 0.71, 0.003, 0.0]),
        torch.zeros_like(means)[:, None],
        0,
    )
    cfg = methods.get("gof").default_config()
    pivots, radii, count = camera_pivots(scene, cameras, cfg.export)
    # The cameras see three centers and clip some corners of the two broad ellipsoids.
    assert count == 4 and 3 < len(pivots) < 27
    torch.testing.assert_close(pivots[-3:], means[:3])
    torch.testing.assert_close(radii[-3:], scales[:3].amax(-1) * 3)
    # Query every pivot, the two sides of the surface, and unobserved space.
    probes = torch.cat(
        (
            pivots,
            tensor([[0.0, 0.0, 1.5], [0, 0, 3.0], [0.39, 0.11, 2.0], [14, 0, 3.0]]),
        )
    )
    field = GOFField(scene, cameras, cfg, SurfaceOperators())
    rasters = []
    for view in cameras:
        projection = tensor(
            [
                [2 * fx / w, 0, 0, 0],
                [0, 2 * fy / h, 0, 0],
                [0, 0, 100 / 99.99, -1 / 99.99],
                [0, 0, 1, 0],
            ]
        )
        matrix = view.world_to_camera.T.contiguous()
        raster = ext.GaussianRasterizer(
            ext.GaussianRasterizationSettings(
                image_height=h,
                image_width=w,
                tanfovx=w / (2 * fx),
                tanfovy=h / (2 * fy),
                kernel_size=0.0,
                subpixel_offset=torch.zeros((h, w, 2), device="cuda"),
                bg=tensor([0, 0, 0]),
                scale_modifier=1.0,
                viewmatrix=matrix,
                projmatrix=matrix @ projection.T.contiguous(),
                sh_degree=0,
                campos=view.origin,
                prefiltered=False,
                debug=False,
            )
        )
        rasters.append(raster)

    def official(points):
        samples = [
            raster.integrate(
                points3D=points,
                means3D=means,
                means2D=torch.zeros_like(means),
                opacities=scene.opacities[:, None],
                scales=scales,
                rotations=rot,
                shs=scene.sh,
            )[1]
            for raster in rasters
        ]
        return torch.stack(samples).amin(0)

    expected = official(probes)
    torch.testing.assert_close(field(probes), expected, atol=8e-5, rtol=3e-4)
    if not check_mesh:
        return
    upstream = os.environ.get("SPLATFORGE_REFERENCE_ROOT")
    if not upstream:
        pytest.skip(
            "Set SPLATFORGE_REFERENCE_ROOT to the GOF checkout to compare triangle cases"
        )
    from splatforge.mesh.tetrahedra import marching_tetrahedra, triangulate
    from splatforge.studio.exporters import GOFExporter
    from splatforge.studio.methods.stochastic_filter import training_sigma

    source = upstream_geometry(upstream)
    source_model = SimpleNamespace(
        get_xyz=means, get_scaling_with_3D_filter=scales, _rotation=rot
    )
    source_cameras = [
        SimpleNamespace(
            image_width=w,
            image_height=h,
            focal_x=fx,
            focal_y=fy,
            world_view_transform=cam.world_to_camera.T,
            R=cam.world_to_camera[:3, :3].T.cpu().numpy(),
            T=cam.world_to_camera[:3, 3].cpu().numpy(),
        )
        for cam in cameras
    ]
    source["compute_3D_filter"](source_model, source_cameras)
    torch.testing.assert_close(
        training_sigma(means, cameras, "gof"), source_model.filter_3D[:, 0]
    )
    true_points, true_radii = source["get_tetra_points"](source_model, source_cameras)
    torch.testing.assert_close(pivots, true_points)
    torch.testing.assert_close(radii, true_radii[:, 0])

    cells = triangulate(pivots.cpu().numpy())
    mesh = runpy.run_path(str(Path(upstream) / "utils/tetmesh.py"))[
        "marching_tetrahedra"
    ]
    edges, widths, faces, _ = mesh(
        pivots[None],
        torch.from_numpy(cells).to(means.device),
        (0.5 - expected[: len(pivots)])[None],
        radii[None, :, None],
    )
    ends, sdf = edges[0]
    left, right = ends.unbind(1)
    side = sdf[:, 0, 0].sign()
    support = (left - right).norm(dim=-1) <= widths[0][:, :, 0].sum(dim=1)
    for _ in range(8):
        mid = (left + right) * 0.5
        move_left = ((0.5 - official(mid)).sign() * side > 0)[:, None]
        left, right = torch.where(move_left, mid, left), torch.where(
            move_left, right, mid
        )
    exact = ((left + right) * 0.5).cpu().numpy()

    from scipy.spatial import cKDTree

    target_vertices = cKDTree(exact)

    def evaluate(x):
        return field(tensor(x)).cpu().numpy()

    pipe = SimpleNamespace(
        gaussian_view=lambda: scene,
        filter_cameras=cameras,
        config=cfg,
        ops=SurfaceOperators(),
    )
    for prune in (False, True):
        v, f = marching_tetrahedra(
            pivots.cpu().numpy(),
            cells,
            field(pivots).cpu().numpy(),
            evaluate,
            level=0.5,
            binary_steps=8,
            edge_scales=radii.cpu().numpy() if prune else None,
            gof_profile=True,
        )
        target_faces = faces[0][support[faces[0]].all(dim=1)] if prune else faces[0]
        error, vertex_ids = target_vertices.query(v)
        assert error.max() < 2e-5
        assert {tuple(sorted(face)) for face in vertex_ids[f]} == {
            tuple(sorted(face)) for face in target_faces.cpu().numpy()
        }
        cfg.export.filter_mesh = prune
        path = tmp_path / f"mesh-{prune}.ply"
        result = GOFExporter().export(pipe, path, cfg.export)
        assert path.is_file() and result["faces"] == len(target_faces)
