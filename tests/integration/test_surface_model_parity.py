"""Parameter and optimizer contracts from the public surface trainers."""

import torch
import pytest
from types import SimpleNamespace

from splatforge.studio.methods import methods
from splatforge.studio.methods.surface_pipeline import Quadrics


def test_milo_zero_sdf_vertex_shared_by_tetrahedra():
    from splatforge.studio.milo_mesh import marching_tetrahedra

    pts = torch.tensor([[0.,0.,0.], [-1.,0.,1.], [1.,0.,1.], [0.,1.,-1.], [0.,-1.,-1.]], requires_grad=True)
    field = torch.tensor([0., 1., 1., -1., -1.], requires_grad=True)
    cells = torch.tensor([[0, 1, 2, 3], [0, 1, 3, 4]])
    mesh = marching_tetrahedra(pts, cells, field)
    assert len(mesh.vertices) == 4 and len(mesh.faces) == 2
    triangles = mesh.vertices[mesh.faces]
    assert (torch.linalg.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]).norm(dim=-1) > 0).all()
    assert len(set(mesh.faces[0].tolist()) & set(mesh.faces[1].tolist())) == 2
    grad_pts, grad_sdf = torch.autograd.grad(mesh.vertices.sum(), (pts, field))
    assert grad_pts.isfinite().all() and grad_sdf.isfinite().all()
    touch = marching_tetrahedra(pts[:4], cells[:1], torch.tensor([0., -1., -1., -1.]))
    assert touch.vertices.shape == touch.faces.shape == (0, 3)



def test_long_edges_still_exclude_faces_that_intersect_at_a_grid_site():
    from splatforge.mesh.tetrahedra import marching_tetrahedra as extract_numpy
    from splatforge.studio.milo_mesh import marching_tetrahedra as extract_torch

    points = torch.tensor([[14., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    cells = torch.tensor([[0, 1, 2, 3]])
    reach = torch.full((4,), .9)
    def field(sites):
        return (14 - sites[:, 0] - sites[:, 1] - 27 * sites[:, 2]) / 13

    assert len(extract_torch(points, cells, field(points)).faces) == 1
    checked = extract_torch(points, cells, field(points), edge_reach=reach)
    assert len(checked.faces) == len(checked.vertices) == 0
    args = (points.numpy(), cells.numpy(), field(points).numpy(), field)
    assert len(extract_numpy(*args)[1]) == 1
    vertices, faces = extract_numpy(*args, edge_scales=reach.numpy())
    assert len(vertices) == len(faces) == 0


def test_milo_restore_refreshed_cells_and_update_existing_sdf_parameter():
    from splatforge.studio.milo_state import MiloMeshState

    old = MiloMeshState(paper_geometry=True)
    raw = torch.full((1, 9), .4)
    cells = torch.tensor([[0, 1, 2, 3]])
    old.initialize(torch.tensor([2]), raw, cells, step=8000)
    optimizer = torch.optim.Adam([old.parameter_group()])
    saved = dict(old.state_dict())
    saved["cells"] = torch.tensor([[0, 1, 2, 4], [0, 2, 3, 4]])
    saved["raw_sdf"] = torch.full_like(raw, .8)
    old.load_state_dict(saved)
    torch.testing.assert_close(old.cells, saved["cells"])
    old.raw_sdf.square().sum().backward()
    optimizer.step()
    assert (old.raw_sdf < saved["raw_sdf"]).all()


@pytest.mark.parametrize("key, values", [
    ("pivot_ids", [-1]), ("cells", [[0, 1, -1, 2]]), ("cells", [[0, 1, 2, 9]])
])
def test_milo_checkpoint_rejects_out_of_bounds_sites_before_restore(key, values):
    from splatforge.studio.milo_state import MiloMeshState

    source = MiloMeshState()
    source.initialize(torch.tensor([0]), torch.zeros(1, 9), torch.tensor([[0, 1, 2, 3]]), step=8000)
    saved = {**source.state_dict(), key: torch.tensor(values)}
    fresh = MiloMeshState()
    with pytest.raises(ValueError, match="index|indices"):
        fresh.load_state_dict(saved)
    assert not fresh.active


def test_quadric_initial_effective_axes_and_appearance_groups():
    cfg = methods.get("qgs").default_config()
    points = torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,2.,0.],[0.,0.,3.]])
    torch.manual_seed(18)
    expected_quats = torch.rand(4,4)
    torch.manual_seed(18)
    model = Quadrics(points,torch.full_like(points,.4),cfg.model,3)
    distance = torch.cdist(points,points).square().sum(1).div(3).sqrt()
    expected = torch.stack((distance,distance,torch.full_like(distance,1e-4)),dim=1)
    signed = model.params["log_scales"].exp() * model.params["axis_sign"].tanh()
    torch.testing.assert_close(signed,expected)
    torch.testing.assert_close(model.params["quats"],expected_quats)
    groups={g["name"]:g["lr"] for g in model.parameter_groups(cfg.train)}
    assert groups["sh_rest"] == groups["sh_dc"]/20


def test_qgs_published_density_defaults():
    cfg=methods.get("qgs").default_config()
    assert cfg.densify.grow_scale_fraction == .0001
    assert cfg.densify.gradient_threshold == .5
    assert cfg.loss.multiview == 1
    assert cfg.data.downscale == 2


@pytest.mark.parametrize("method_name,constant", [("qgs", 3.), ("2dgs", 1.)])
def test_surface_normal_uses_raw_normals_frozen_alpha_and_full_image(method_name, constant):
    method = methods.get(method_name)
    cfg = method.default_config()
    alpha = torch.full((5, 7, 1), .35, requires_grad=True)
    depth = torch.full_like(alpha, 2., requires_grad=True)
    raw = torch.zeros(5, 7, 3)
    raw[..., 2] = -.2
    raw.requires_grad_()
    image = SimpleNamespace(depth=depth, normal_numerator=raw, alpha=alpha,
                            normals=torch.nn.functional.normalize(raw, dim=-1),
                            distortion_l2=torch.zeros_like(alpha))
    sample = {"camera": SimpleNamespace(K=torch.eye(3), width=7, height=5), "mask": torch.zeros_like(alpha)}
    def ops(name, z, K):
        from splatforge.providers.torch.gaussian.reference import depth_normals
        return depth_normals(z, K)
    terms = method(cfg).regularization(SimpleNamespace(ops=ops), sample, image, 7000)
    loss = terms["surface_normal"]
    factor = torch.sigmoid(raw.new_tensor(10.)) if method_name == "qgs" else 1.
    expected = cfg.loss.normal * factor * (constant - .35 * .2 * 15 / 35)
    torch.testing.assert_close(loss, raw.new_tensor(float(expected)))
    grad, grad_alpha = torch.autograd.grad(loss, (raw, alpha), allow_unused=True)
    assert grad_alpha is None
    torch.testing.assert_close(grad[2, 3, 2], raw.new_tensor(cfg.loss.normal * .35 / 35) * factor)
    assert grad[0].count_nonzero() == 0


def test_disk_split_stays_on_rotated_parent_plane():
    from splatforge.providers.torch.gaussian.reference import rotation_matrix
    from splatforge.studio.methods.surface_pipeline import GaussianDisks, SurfaceDensifier

    cfg = methods.get("2dgs").default_config()
    assert cfg.model.paper_sh_lr_split
    points = torch.tensor([[0., 0., 1.], [1., 2., 3.]])
    disks = GaussianDisks(points, torch.zeros_like(points), cfg.model, 1)
    assert disks.params["log_scales"].shape == (2, 2)
    densifier = SurfaceDensifier(cfg.densify, disks)
    parents, means, raw = densifier.split_children(disks, torch.arange(2))
    world_normal = rotation_matrix(disks.quats[parents])[..., 2]
    normal_offset = ((means - points[parents]) * world_normal).sum(-1)
    torch.testing.assert_close(normal_offset, torch.zeros_like(normal_offset), atol=2e-6, rtol=0.)
    torch.testing.assert_close(raw.exp(), disks.scales[parents, :2] / 1.6)


def test_milo_published_reductions_and_gradient_signs():
    from splatforge.studio.milo_supervision import mesh_image_means, occupancy_means

    assert methods.get("milo").default_config().milo.photometric_reduction == 'pixel-mean'
    depths = torch.tensor([[[2.], [4.]]], requires_grad=True)
    normals = torch.zeros(1, 2, 3)
    normals[..., 2] = -1
    mesh = SimpleNamespace(depth=torch.tensor([[[0.], [2.]]]), normals=-normals)
    terms = mesh_image_means(depths, normals, mesh, 2.)
    torch.testing.assert_close(terms["mesh_depth"], torch.tensor(.025) * torch.log(torch.tensor(2.)))
    torch.testing.assert_close(terms["mesh_normal"], torch.tensor(0.))
    grad, = torch.autograd.grad(terms["mesh_depth"], (depths,))
    torch.testing.assert_close(grad, torch.tensor([[[0.], [.00625]]]))
    raw = torch.zeros(2, 9, requires_grad=True)
    inside = torch.zeros_like(raw, dtype=torch.bool)
    inside[0, :3] = True
    loss = occupancy_means(raw, inside)["mesh_interior"]
    torch.testing.assert_close(loss, .005 * torch.log(torch.tensor(2.)) / 6)
    grad, = torch.autograd.grad(loss, (raw,))
    assert (grad[inside] > 0).all() and (grad[~inside] < 0).all()


def test_milo_fusion_default_values_and_global_refresh_schedule():
    from splatforge.studio.cameras import Camera
    from splatforge.studio.milo_state import MiloMeshState
    from splatforge.studio.milo_supervision import DepthObservation, fuse_pivot_tsdf

    camera = Camera(torch.eye(3), torch.eye(4), 3, 3)
    flat = torch.ones(3, 3)
    observation = DepthObservation(camera, flat, flat.bool())
    points = torch.tensor([[0., 0., .5], [0., 0., .99], [0., 0., 1.01], [0., 0., 2.1], [20., 0., 1.]])
    sdf, count = fuse_pivot_tsdf(points, [observation], .02)
    torch.testing.assert_close(sdf, torch.tensor([1., .5, -.5, -1., -1.]))
    assert count.tolist() == [1, 1, 1, 0, 0]
    binary, _ = fuse_pivot_tsdf(points, [observation], 1., binary=True)
    assert binary.tolist() == [False, False, True, True, True]
    mesh = MiloMeshState(paper_geometry=True)
    assert mesh.refresh_due(8499, 8000, 500)
    assert not mesh.refresh_due(8500, 8499, 500)
    assert mesh.refresh_due(8199, 8000, 200)


def test_bounded_disk_fusion_uses_camera_focus_and_writes_plane(tmp_path):
    pytest.importorskip("open3d")
    from dataclasses import replace
    from plyfile import PlyData
    from splatforge.studio.cameras import Camera
    from splatforge.studio.exporters import TSDFExporter, surface_tsdf_settings

    K = torch.tensor([[28., 0., 16.], [0., 28., 12.], [0., 0., 1.]])
    eye = torch.eye(4)
    camera = Camera(K, eye, 32, 24)
    rotated = torch.tensor([[0., 0., -1., 1.], [0., 1., 0., 0.],
                            [1., 0., 0., 1.], [0., 0., 0., 1.]])
    recipe = methods.get("2dgs").default_config().export
    grid = surface_tsdf_settings([camera, replace(camera, world_to_camera=rotated)], recipe)
    assert grid.depth_max == pytest.approx(2.)
    assert grid.voxel_size == pytest.approx(2 / 1024)
    assert grid.truncation == pytest.approx(10 / 1024)
    cfg = replace(grid, voxel_size=.04, truncation=.12)
    img = torch.ones(24, 32, 1)
    sample = {"camera": camera, "mask": img}
    data = SimpleNamespace(train_indices=[0], frames=[SimpleNamespace(camera=camera)],
                           sample=lambda index, device: sample)
    # Low accumulated alpha must still contribute to bounded fusion.
    output = SimpleNamespace(rgb=img.expand(-1,-1,3)*.5, alpha=img*.02, depth=img)
    pipeline = SimpleNamespace(data=data, method=SimpleNamespace(name="2dgs"),
                               model=SimpleNamespace(device="cpu"), render=lambda camera: output)
    path = tmp_path / "plane.ply"
    report = TSDFExporter().export(pipeline, path, cfg)
    assert report["exporter"] == "tsdf-open3d" and report["faces"] >= 50
    vertices = PlyData.read(path)["vertex"].data
    assert abs(float(vertices["z"].mean()) - 1) < .02
