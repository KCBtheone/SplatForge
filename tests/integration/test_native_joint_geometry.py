"""Regression checks across the native SuGaR and GSDF trainer boundaries."""

import json
import math
import sys

import numpy as np
from plyfile import PlyData, PlyElement
import pytest
import torch

from splatforge.mesh.formats import read_mesh
from splatforge.providers.torch.gaussian.reference import rotation_matrix
from splatforge.studio.demo import make_demo
from splatforge.studio.methods import methods
from splatforge.studio.methods.joint_sdf import SDFMesh
from splatforge.studio.cameras import Camera
from splatforge.studio.config import RenderConfig
from splatforge.studio.renderers import GaussianView, TorchRenderer
from splatforge.studio.trainer import Trainer, load_run


@pytest.mark.parametrize("resolution,level", [(9, 0.), (8, .107)])
def test_sdf_export_splits_a_plane_without_cracks_or_spurious_triangles(tmp_path, resolution, level):
    from types import SimpleNamespace
    from splatforge.studio.methods.joint_sdf import SDFMesh

    model = SimpleNamespace(joint_updates=1, radius=torch.tensor(1.), center=torch.zeros(3),
                            means=torch.zeros(1, 3), device="cpu", field=lambda p: (p[:, 0] - level, None))
    path = tmp_path / "surface.ply"
    cfg = SimpleNamespace(mesh_resolution=resolution, query_chunk=17, binary_steps=8)
    SDFMesh().export(SimpleNamespace(model=model), path, cfg)
    from plyfile import PlyData
    mesh = PlyData.read(path)
    xyz = np.column_stack([mesh["vertex"][k] for k in "xyz"])
    faces = np.stack(mesh["face"]["vertex_indices"])
    triangles = xyz[faces]
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    assert (cross[:, 0] > 0).all()
    assert cross[:, 0].sum() / 2 == pytest.approx(2.3**2, rel=1e-5)
    if level == 0:
        assert (xyz[:, 0] == 0).all()
        assert len(np.unique(xyz, axis=0)) == len(xyz) == resolution**2
        assert len(faces) == 2 * (resolution - 1)**2
    else:
        assert np.max(np.abs(xyz[:, 0] - level)) < (2.3 / (resolution - 1)) / 256



def test_gof_keeps_edge_bisection_when_a_tetrahedron_touches_the_level():
    from splatforge.mesh.tetrahedra import marching_tetrahedra

    sites = np.vstack((np.zeros(3), np.eye(3)))
    cells = np.array([[0, 1, 2, 3]])
    def field(points):
        return -points.sum(axis=1)

    generic_vertices, generic_faces = marching_tetrahedra(
        sites, cells, field(sites), field, binary_steps=3
    )
    assert generic_vertices.shape == generic_faces.shape == (0, 3)
    gof_vertices, gof_faces = marching_tetrahedra(
        sites, cells, field(sites), field, binary_steps=3, gof_profile=True
    )
    assert gof_faces.shape == (1, 3)
    np.testing.assert_allclose(gof_vertices, np.eye(3) / 16)


@pytest.fixture(autouse=True)
def reject_reference_imports(monkeypatch):
    forbidden = {
        "gaussian_renderer",
        "pytorch3d",
        "pytorch_lightning",
        "instant_nsr",
        "sugar_trainers",
        "sugar_scene",
        "gaussian_splatting",
        "gsplat",
        "diff_gaussian_rasterization",
        "simple_knn",
    }

    class BlockReference:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.split(".", 1)[0] in forbidden:
                pytest.fail(f"Native recipe imported {fullname}")

    monkeypatch.setattr(sys, "meta_path", [BlockReference(), *sys.meta_path])


@pytest.fixture
def small_scene(tmp_path):
    root = make_demo(tmp_path / "scene", width=14, height=12, points=20, views=3)
    scene = json.loads((root / "scene.json").read_text())
    checkpoint = tmp_path / "gaussian-run"
    model_path = checkpoint / "point_cloud" / "iteration_7000" / "point_cloud.ply"
    model_path.parent.mkdir(parents=True)
    cameras = []
    for i, frame in enumerate(scene["frames"]):
        pose = np.array(frame["transform_matrix"])
        cameras.append(
            dict(
                img_name=f"{i:03}",
                width=14,
                height=12,
                fx=scene["fl_x"],
                fy=scene["fl_y"],
                rotation=pose[:3, :3].tolist(),
                position=pose[:3, 3].tolist(),
            )
        )
    (checkpoint / "cameras.json").write_text(json.dumps(cameras))
    with np.load(root / "points.npz") as cloud:
        xyz = cloud["points"]
        rows = np.zeros(
            len(xyz),
            dtype=[(n, "f4") for n in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2")],
        )
        for i, name in enumerate("xyz"):
            rows[name] = xyz[:, i]
            rows[f"f_dc_{i}"] = (cloud["colors"][:, i] - 0.5) / 0.28209479177387814
    PlyData([PlyElement.describe(rows, "vertex")]).write(str(model_path))
    surface = tmp_path / "surface.ply"
    vertices = np.array(
        [
            (-0.38, -0.36, 1.7, 255, 0, 0),
            (0.42, -0.32, 1.8, 0, 255, 0),
            (0.36, 0.35, 2.0, 0, 0, 255),
            (-0.34, 0.37, 1.72, 255, 255, 255),
        ],
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ],
    )
    faces = np.array(
        [([0, 1, 2],), ([0, 2, 3],)], dtype=[("vertex_indices", "i4", (3,))]
    )
    PlyData(
        [PlyElement.describe(vertices, "vertex"), PlyElement.describe(faces, "face")]
    ).write(str(surface))
    return root, checkpoint, surface


def config(name, scene, output):
    root, checkpoint, surface = scene
    cfg = methods.get(name).default_config()
    cfg.data.source, cfg.data.downscale = str(root), 1
    cfg.train.output, cfg.train.device = str(output), "cpu"
    cfg.train.steps, cfg.train.checkpoint_every = 3, 1
    cfg.train.eval_every, cfg.train.log_every = 0, 1
    cfg.train.retain_checkpoints = 4
    cfg.model.sh_degree = 1
    if name == "sugar":
        cfg.data.checkpoint, cfg.data.surface = str(checkpoint), str(surface)
        cfg.data.gaussians_per_triangle = 3
    else:
        cfg.model.hash_log2_size = 10
        cfg.train.gaussian_warmup = 1
        cfg.train.sdf_samples, cfg.train.sdf_rays = 8, 32
        cfg.export.mesh_resolution = 12
    return cfg.validate()


@pytest.mark.parametrize("name", ["sugar", "gsdf"])
def test_studio_cuda_joint_optimizer_step(name, studio_cuda_launches, small_scene, tmp_path):
    updates = []
    for native_cuda in (False, True):
        torch.manual_seed(71)
        cfg = config(name, small_scene, tmp_path / ("native" if native_cuda else "torch"))
        cfg.train.device = "cuda"
        cfg.render.native_cuda = native_cuda
        pipeline = methods.get(name).make_pipeline(cfg.validate())
        sample = pipeline.data.sample(0, pipeline.model.device)
        optimizer = torch.optim.Adam(pipeline.parameters(), lr=1e-4)
        if name == "sugar":
            parameter = pipeline.model.vertices
            step = 0
        else:
            parameter = pipeline.model.encoding.tables[0]
            step = cfg.train.gaussian_warmup + cfg.loss.geometric_start
            weight = pipeline.model.geometry[0].parametrizations.weight.original1
            with torch.no_grad():
                weight[:, 3:] += 0.001
        loss, _, _ = pipeline.training_loss(sample, step)
        loss.backward()
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().max() > 0
        before = parameter.detach().clone()
        optimizer.step()
        assert (parameter != before).any() and torch.isfinite(parameter).all()
        updates.append((loss.detach(), parameter.grad.detach(), parameter.detach()))
    for actual, expected in zip(updates[1], updates[0]):
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=2e-6)
    required = {"bound_forward", "bound_backward"} if name == "sugar" else {"grid_forward", "grid_backward"}
    assert required <= studio_cuda_launches


@pytest.mark.parametrize("k", [1, 3, 4, 6])
def test_mesh_color_packing_and_deformed_tangent_plane(k, small_scene, tmp_path):
    cfg = config("sugar", small_scene, tmp_path / "sugar")
    # The PLY-file input must discover cameras.json even without a COLMAP scene.
    cfg.data.checkpoint = str(
        small_scene[1] / "point_cloud/iteration_7000/point_cloud.ply"
    )
    cfg.data.gaussians_per_triangle = k
    model = methods.get("sugar").make_pipeline(cfg).model
    tri = model.vertices[model.faces]
    edge = (tri - tri.roll(1, 1)).norm(dim=-1).min(dim=1).values
    radius = {
        1: 1 / (2 * math.sqrt(3)),
        3: 1 / (2 * (1 + math.sqrt(3))),
        4: 1 / (4 * math.sqrt(3)),
        6: 1 / (4 + 2 * math.sqrt(3)),
    }[k]
    torch.testing.assert_close(model.scales[:, 0], (edge * radius).repeat_interleave(k))
    torch.testing.assert_close(
        model.sh[:k, 0] * 0.28209479177387814 + 0.5, model.weights
    )
    with torch.no_grad():
        model.vertices[2] += model.vertices.new_tensor([0.1, -0.06, 0.21])
        model.angle.copy_(torch.linspace(0.03, 0.83, model.count))
    tri = model.vertices[model.faces]
    normals = torch.nn.functional.normalize(
        torch.linalg.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), dim=-1
    )
    rot = rotation_matrix(model.quats)
    torch.testing.assert_close(
        rot[:, :, 2], normals.repeat_interleave(k, 0), atol=1e-6, rtol=1e-5
    )
    residual = ((model.means.reshape(2, k, 3) - tri[:, :1]) * normals[:, None]).sum(-1)
    assert residual.abs().max() < 2e-6
    torch.testing.assert_close(
        rot.transpose(1, 2) @ rot,
        torch.eye(3).expand(model.count, -1, -1),
        atol=2e-6,
        rtol=1e-5,
    )


def test_bound_normal_loss_uses_every_pair_at_a_shared_edge(small_scene, tmp_path):
    from splatforge.mesh.io import write_mesh

    cfg = config("sugar", small_scene, tmp_path / "s")
    xyz = np.array([[0, 0, 2], [1, 0, 2], [0, 1, 2], [0, -1, 2], [0, 1, 3]])
    faces = np.array([[0, 1, 2], [0, 1, 3], [1, 0, 4]])
    cfg.data.surface = str(tmp_path / "fan.ply")
    write_mesh(cfg.data.surface, xyz, faces)
    method = methods.get("sugar")(cfg)
    pipe = method.make_pipeline(cfg)
    # Cross-sections perpendicular to the common x-axis give the three
    # dihedral angles directly, independently of each triangle's winding.
    vertices = pipe.model.vertices
    directions = torch.nn.functional.normalize(vertices[2:, 1:] - vertices[0, 1:], dim=1)
    cosine = directions @ directions.T
    expected = (1 + cosine[[0, 0, 1], [1, 2, 2]]).mean() * cfg.loss.normal
    loss = method.regularization(pipe, None, None, 0)["mesh_normal"]
    assert len(pipe.model.neighbors) == 3
    torch.testing.assert_close(loss, expected)
    grad, = torch.autograd.grad(loss, vertices)
    reference, = torch.autograd.grad(expected, vertices)
    torch.testing.assert_close(grad[2:], reference[2:])

    state = pipe.state_dict()
    state["model"]["faces"] = pipe.model.faces[:, [0, 2, 1]].clone()
    state["model"]["faces"][1] = pipe.model.faces[1]
    state["model"]["neighbors"] = torch.tensor([[0, 1], [0, 2]])  # Legacy first-face cache.
    pipe.load_state_dict(state)
    restored = method.regularization(pipe, None, None, 0)["mesh_normal"]
    torch.testing.assert_close(restored, expected)
    torch.testing.assert_close(torch.autograd.grad(restored, vertices)[0], grad)


def test_bound_vertex_adam_uses_mesh_size_and_camera_extent(small_scene, tmp_path):
    cfg = config("sugar", small_scene, tmp_path / "s")
    pipe = methods.get("sugar").make_pipeline(cfg)
    optimizer = torch.optim.Adam(pipe.parameter_groups(), eps=1e-15)
    positions = pipe.model.vertices
    for step in [0, 14999, 29999]:
        pipe.update_learning_rates(step, optimizer)
        phase = (step + 1) / 30_000
        scale = 10 * float(pipe.camera_extent) / math.sqrt(len(positions))
        expected = scale * cfg.train.means_lr**(1 - phase) * cfg.train.means_lr_final**phase
        vertex_group = next(g for g in optimizer.param_groups if g["name"] == "vertices")
        assert vertex_group["lr"] == pytest.approx(expected)
        before = positions.detach().clone()
        positions.grad = torch.ones_like(positions)
        optimizer.step()
        torch.testing.assert_close(before - positions, torch.full_like(positions, expected),
                                   atol=1.3e-7, rtol=1e-4)


def test_bound_legacy_sh_adam_moments_split_on_resume(small_scene, tmp_path):
    cfg = config("sugar", small_scene, tmp_path / "s")
    pipe = methods.get("sugar").make_pipeline(cfg)
    saved = pipe.state_dict()
    model = saved["model"]
    model["sh"] = torch.cat((model.pop("sh_dc"), model.pop("sh_rest")), dim=1)
    pipe.load_state_dict(saved)
    old = pipe.model.sh
    optimizer = torch.optim.Adam(pipe.parameter_groups(), eps=1e-15)
    old.grad = torch.ones_like(old)
    optimizer.step()
    prior = old.detach().clone()
    saved_moment = optimizer.state[old]["exp_avg"].clone()
    pipe.update_learning_rates(5, optimizer)
    torch.testing.assert_close(optimizer.state[pipe.model.sh_rest]["exp_avg"], saved_moment[:, 1:])
    pipe.model.sh_dc.grad = torch.ones_like(pipe.model.sh_dc)
    pipe.model.sh_rest.grad = torch.ones_like(pipe.model.sh_rest)
    optimizer.step()
    delta = prior - pipe.model.sh
    torch.testing.assert_close(delta[:, :1], 20 * delta[:, 1:2], atol=1e-7, rtol=1e-5)


def test_bound_photometric_gradients_through_thin_tilted_faces(small_scene, tmp_path):
    cfg = config("sugar", small_scene, tmp_path / "s")
    pipe = methods.get("sugar").make_pipeline(cfg)
    with torch.no_grad():
        # An isotropic in-plane Gaussian has zero angle derivative by symmetry.
        pipe.model.log_radii[:, 0] -= 0.6
    sample = pipe.data.sample(0)
    loss, _, _ = pipe.training_loss(sample, 0)
    loss.backward()
    for p in (
        pipe.model.vertices,
        pipe.model.angle,
        pipe.model.log_radii,
        pipe.model.sh_dc,
        pipe.model.opacity,
    ):
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 1e-9
    # Differentiate the central pixel inside the splat footprint, away from
    # discrete clipping at the three-sigma support. Double precision avoids
    # subtracting rounded full-image SSIM values in the numerical oracle.
    pipe.model.double()
    camera = sample["camera"].to("cpu", dtype=torch.float64)

    def probe():
        return pipe.render(camera).rgb[camera.height // 2, camera.width // 2, 1]

    eps = 1e-5
    derivative = torch.autograd.grad(probe(), pipe.model.vertices)[0][2, 0].item()
    with torch.no_grad():
        orig = pipe.model.vertices[2, 0].item()
        pipe.model.vertices[2, 0] = orig + eps
        hi = probe().item()
        pipe.model.vertices[2, 0] = orig - eps
        lo = probe().item()
    assert abs(derivative) > 1e-7
    assert derivative == pytest.approx((hi - lo) / (2 * eps), abs=5e-7, rel=1e-4)


def test_bound_export_rejects_triangle_collapsed_after_training(small_scene, tmp_path):
    cfg = config("sugar", small_scene, tmp_path / "s")
    p = methods.get("sugar").make_pipeline(cfg)
    with torch.no_grad():
        p.model.vertices[1].copy_(p.model.vertices[2])
    with pytest.raises(ValueError, match="nondegenerate"):
        p.save_representation(tmp_path)
    assert not (tmp_path / "gaussians.ply").exists()


def test_joint_depth_gate_rejects_outliers_and_detaches_target():
    from splatforge.studio.methods.joint_sdf import _depth_loss
    pred = torch.tensor([0.0, 0.16, 0.30, 2.0], requires_grad=True)
    target = torch.zeros_like(pred, requires_grad=True)
    early = _depth_loss(pred, target, 2.0, 0.5)
    late = _depth_loss(pred, target, 2.0, 0.1)
    torch.testing.assert_close(early, torch.tensor((0.08 + 0.15) / 2))
    torch.testing.assert_close(late, torch.tensor(0.08))
    late.backward()
    torch.testing.assert_close(pred.grad, torch.tensor([0.0, 0.5, 0.0, 0.0]))
    assert target.grad is None


def test_grid_trilinear_gradient_and_progressive_levels():
    from splatforge.studio.methods.gsdf_field import ProgressiveGrid, smoothing_weight
    grid = ProgressiveGrid("dtu", 15).double()
    grid_index = torch.arange(32 ** 3)
    ramp = 2 * (grid_index % 32) - 3 * (grid_index // 32 % 32) + grid_index // 1024
    with torch.no_grad():
        grid.tables[0][:, 0].copy_(ramp)
        grid.tables[4].fill_(0.2)
    x = torch.tensor([[0.241, 0.454, 0.753]], dtype=torch.float64, requires_grad=True)
    y = grid(x, 6999)
    expected = (x * x.new_tensor([2., -3., 1.])).sum() * 31
    torch.testing.assert_close(y[0, 3], expected)
    gradient, = torch.autograd.grad(y[0, 3], x)
    torch.testing.assert_close(gradient, x.new_tensor([[62., -93., 31.]]))
    assert grid.level_count(6999) == 4 and grid.level_count(7000) == 5
    assert y[:, 11:].count_nonzero() == 0
    high = grid(x, 7000)
    torch.testing.assert_close(high[:, 11:13], x.new_full((1, 2), 0.2))
    high[:, 11].sum().backward()
    assert grid.tables[4].grad.norm() > 0 and grid.tables[5].grad is None
    assert smoothing_weight(0, "tnt") == 0 and smoothing_weight(2000, "tnt") == 1
    assert smoothing_weight(2001, "dtu") == 0.01


def test_curvature_is_tangent_normal_angle_with_parameter_gradient():
    from splatforge.studio.methods.gsdf_field import normal_variation
    tilt = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
    points = torch.tensor([[0.3, 0.1, -0.2]], dtype=torch.float64, requires_grad=True)
    def field(xyz):
        x, _, z = xyz.unbind(-1)
        return z + tilt * x.square(), None
    normals = torch.stack((2 * tilt * points[:, 0], points[:, 1] * 0, torch.ones_like(points[:, 2])), -1)
    normals = torch.nn.functional.normalize(normals, dim=-1)
    direction = points.new_tensor([[0., 1., 0.]])
    curvature = normal_variation(field, points, normals, 0.1, direction)
    shifted_x = points[0, 0] - 0.1 * normals[0, 2]
    angle = (torch.atan(2 * tilt * points[0, 0]) - torch.atan(2 * tilt * shifted_x)).abs() / math.pi
    torch.testing.assert_close(curvature, angle)
    actual, = torch.autograd.grad(curvature, tilt, retain_graph=True)
    expected, = torch.autograd.grad(angle, tilt)
    torch.testing.assert_close(actual, expected)


def test_scaffold_offsets_heads_empty_mask_and_schedules(small_scene, tmp_path):
    cfg = config("gsdf", small_scene, tmp_path / "g")
    pipe = methods.get("gsdf").make_pipeline(cfg)
    model = pipe.model
    camera = pipe.data.sample(0)["camera"]
    assert model.params["offsets"].shape == (model.count, 10, 3)
    assert model.params["latent"].shape == (model.count, 32)
    assert model.params["offsets"].count_nonzero() == 0
    torch.testing.assert_close(model.scales, model.params["offset_log_scales"].exp())
    with torch.no_grad():
        for head in (model.opacity_head, model.color_head, model.covariance_head):
            for param in head.parameters():
                param.zero_()
        model.opacity_head[-2].bias[::2] = 0.3
        model.covariance_head[-1].bias.reshape(10, 7)[:, 3] = 2
        model.color_head[-2].bias.fill_(0.7)
        model.params["offsets"][:, ::2] = 0.3
    view, indices = model.decode(camera)
    assert len(indices) == 5 * model.count
    torch.testing.assert_close(view.means, model.means[indices] + 0.3 * model.scales[indices])
    torch.testing.assert_close(view.scales, model.scales[indices] / 2)
    torch.testing.assert_close(view.quats[:, 0], torch.ones_like(view.quats[:, 0]))
    torch.testing.assert_close(view.opacities, torch.full_like(view.opacities, math.tanh(0.3)))
    rgb = view.sh[:, 0] * 0.28209479177387814 + 0.5
    torch.testing.assert_close(rgb, torch.full_like(rgb, torch.sigmoid(torch.tensor(0.7)).item()))
    optimizer = torch.optim.Adam(pipe.parameter_groups())
    pipe.update_learning_rates(45000, optimizer)
    rates = {g["name"]: g["lr"] for g in optimizer.param_groups}
    assert rates["means"] == 0 and rates["color_head"] == pytest.approx(0.00005)
    assert rates["offsets"] == pytest.approx(0.0001 * float(pipe.camera_extent))
    with torch.no_grad():
        model.opacity_head[-2].bias.fill_(-0.1)
    output = pipe.render(camera)
    assert output.alpha.count_nonzero() == 0
    loss = pipe.training_loss(pipe.data.sample(0), 0)[0]
    assert loss.isfinite()
    loss.backward()


def test_scaffold_growth_and_prune_preserve_adam_rows(small_scene, tmp_path):
    cfg = config("gsdf", small_scene, tmp_path / "g")
    cfg.densify.interval = 2
    cfg.densify.max_gaussians = 25
    pipe = methods.get("gsdf").make_pipeline(cfg)
    model, density = pipe.model, pipe.densifier
    optimizer = torch.optim.Adam(pipe.parameter_groups())
    latent = model.params["latent"]
    latent.grad = torch.arange(model.count, dtype=latent.dtype)[:, None].expand_as(latent).clone()
    optimizer.step()
    moments = optimizer.state[latent]["exp_avg"].clone()
    count = model.count
    with torch.no_grad():
        model.params["offsets"].normal_(0, 2)
        density.observations.fill_(8)
        density.offset_visits.fill_(8)
        density.offset_gradient.fill_(0.2)
        density.positive_opacity.fill_(8)
        density.positive_opacity[0] = 0
    torch.manual_seed(21)
    density.adjust(model, optimizer, guided=False)
    # Five new cells fit before pruning. Anchor zero is removed for low occupancy.
    assert model.count == count - 1 + 5
    assert density.offset_visits.shape == (model.count, 10)
    assert model.params["offsets"][-5:].count_nonzero() == 0
    saved = optimizer.state[model.params["latent"]]["exp_avg"]
    torch.testing.assert_close(saved[:count - 1], moments[1:])
    assert saved[count - 1:].count_nonzero() == 0


def test_old_native_gsdf_config_recreates_original_training_objective(small_scene, tmp_path):
    import yaml
    from splatforge.studio.config import load_config
    from splatforge.studio.losses import photometric_loss
    cfg = config("gsdf", small_scene, tmp_path / "g")
    current = tmp_path / "modern.yaml"
    cfg.save(current)
    assert load_config(current).model.architecture == "scaffold-grid"
    record = cfg.to_dict()
    record["model"].pop("architecture")
    record["model"].pop("hash_log2_size")
    record["train"].update(means_lr=0.00016, means_lr_final=0.0000016)
    old = tmp_path / "original.yaml"
    old.write_text(yaml.safe_dump(record))
    recovered = load_config(old)
    pipe = methods.get("gsdf").make_pipeline(recovered)
    assert pipe.model.legacy and pipe.model.offsets_per_anchor == 4
    sample = pipe.data.sample(0)
    loss, terms, out = pipe.training_loss(sample, 0)
    assert set(terms) == {"gaussian_rgb"}
    torch.testing.assert_close(loss, photometric_loss(out.rgb, sample["image"], recovered.loss.ssim))
    _, terms, _ = pipe.training_loss(sample, 1)
    assert set(terms) == {"gaussian_rgb", "sdf_rgb", "eikonal", "gaussian_from_sdf", "sdf_from_gaussian"}
    torch.testing.assert_close(terms["gaussian_from_sdf"], terms["sdf_from_gaussian"])


def test_scaffold_training_rgb_and_world_normal_use_sampled_background(small_scene, tmp_path, monkeypatch):
    from splatforge.studio.losses import paper_photometric_loss
    from splatforge.studio.methods import joint_sdf
    cfg = config("gsdf", small_scene, tmp_path / "g")
    cfg.loss.geometric_start = 0
    pipe = methods.get("gsdf").make_pipeline(cfg)
    sample = pipe.data.sample(0)
    bg = torch.tensor([0.17, 0.52, 0.31])
    monkeypatch.setattr(torch, "rand_like", lambda value: bg.to(value))
    captures = []
    original = joint_sdf._normal_loss
    def capture(first, second):
        captures.append((first, second))
        return original(first, second)
    monkeypatch.setattr(joint_sdf, "_normal_loss", capture)
    # Select every pixel in raster order for an independent normal readout.
    monkeypatch.setattr(torch, "randperm", lambda n, device: torch.arange(n, device=device))
    cfg.train.sdf_rays = sample["mask"].numel()
    _, terms, out = pipe.training_loss(sample, cfg.train.gaussian_warmup)
    expected_rgb = out.rgb + (1 - out.alpha) * bg
    torch.testing.assert_close(terms["gaussian_rgb"], paper_photometric_loss(expected_rgb, sample["image"], cfg.loss.ssim))
    raw = out.normal_numerator @ sample["camera"].world_to_camera[:3, :3]
    expected = torch.nn.functional.normalize(raw + (1 - out.alpha) * bg, dim=-1).reshape(-1, 3)
    assert len(captures) == 2 and len(captures[0][0]) > 0
    distances = torch.cdist(captures[0][0], expected)
    assert distances.amin(dim=1).max() < 0.001


def test_joint_warmup_cross_branch_gradients_and_export_gate(small_scene, tmp_path, monkeypatch):
    torch.manual_seed(71)
    cfg = config("gsdf", small_scene, tmp_path / "g")
    pipe = methods.get("gsdf").make_pipeline(cfg)
    model = pipe.model
    sample = pipe.data.sample(0)
    loss, terms, _ = pipe.training_loss(sample, 0)
    assert set(terms) == {"gaussian_rgb", "gaussian_scale"}
    loss.backward()
    assert model.params["offsets"].grad.norm() > 0
    assert all(p.grad is None for p in model.geometry.parameters())
    path = tmp_path / "before.ply"
    with pytest.raises(ValueError, match="joint optimizer"):
        SDFMesh().export(pipe, path, cfg.export)
    assert not path.exists()
    guides = []
    render = model.sdf_render
    def record(start, rays, hint, count):
        guides.append(hint)
        return render(start, rays, hint, count)
    monkeypatch.setattr(model, "sdf_render", record)
    pipe.training_loss(sample, 1)
    assert guides[-1] is None
    loss, terms, _ = pipe.training_loss(sample, 1 + cfg.loss.geometric_start)
    assert guides[-1] is not None and not guides[-1].requires_grad
    geometry_weight = model.geometry[0].parametrizations.weight.original1
    anchor_weight = model.params["means"]
    for name, active, inactive in (
        ("gaussian_from_sdf", anchor_weight, geometry_weight),
        ("sdf_from_gaussian", geometry_weight, anchor_weight),
    ):
        grad, blocked = torch.autograd.grad(
            terms[name], (active, inactive), allow_unused=True, retain_graph=True
        )
        assert grad.norm() > 0 and grad.isfinite().all() and blocked is None
    loss.backward()
    for p in (
        geometry_weight,
        model.log_sharpness,
        model.appearance_sdf[0].weight,
        model.color_head[0].weight,
        model.covariance_head[0].weight,
        model.opacity_head[0].weight,
        model.params["latent"],
        model.params["offsets"],
    ):
        assert p.grad.norm() > 0 and p.grad.isfinite().all()


@pytest.mark.parametrize("mode", ["ewa", "scaffold"])
def test_gaussian_depth_and_color_against_sorted_projection(mode):
    # Both means project to pixel (2, 1). The off-axis ray discriminates
    # Euclidean distance and camera z. Low opacity detects premature normalization.
    dtype = torch.float64
    K = torch.tensor([[5.0, 0.0, 1.5], [0.0, 5.0, 1.5], [0.0, 0.0, 1.0]], dtype=dtype)
    camera = Camera(K, torch.eye(4, dtype=dtype), 4, 3)
    positions = torch.tensor([[0.4, 0.0, 2.0], [0.6, 0.0, 3.0]], dtype=dtype)
    alphas = torch.tensor([0.35, 0.60], dtype=dtype, requires_grad=True)
    colors = torch.tensor([[0.8, 0.3, 0.2], [0.1, 0.5, 0.9]], dtype=dtype)
    v = GaussianView(
        positions,
        torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2, dtype=dtype),
        torch.tensor([[0.2, 0.1, 1e-7]] * 2, dtype=dtype),
        alphas,
        ((colors - 0.5) / 0.28209479177387814)[:, None],
        0,
    )
    out = TorchRenderer(RenderConfig(background=(0.0, 0.0, 0.0)), mode=mode).render(
        v, camera
    )
    weights = torch.stack((alphas[0], (1 - alphas[0]) * alphas[1]))
    rgb = (weights[:, None] * colors).sum(0)
    torch.testing.assert_close(out.rgb[1, 2], rgb)
    torch.testing.assert_close(out.alpha[1, 2, 0], weights.sum())
    blended = out.depth[1, 2, 0] * out.alpha[1, 2, 0]
    oracle = (weights * positions[:, 2]).sum()
    if mode == "scaffold":
        blended *= math.sqrt(1.04)
        oracle = (weights * positions.norm(dim=-1)).sum()
    torch.testing.assert_close(blended, oracle)
    (rgb_grad,) = torch.autograd.grad(out.rgb[1, 2, 0], (alphas,))
    torch.testing.assert_close(
        rgb_grad,
        torch.stack(
            (colors[0, 0] - alphas[1] * colors[1, 0], (1 - alphas[0]) * colors[1, 0])
        ),
    )


@pytest.mark.parametrize(
    "key,value", [("sdf_samples", 4.5), ("gaussian_warmup", True), ("sdf_rays", 0)]
)
def test_joint_config_requires_valid_sampling(key, value, small_scene, tmp_path):
    cfg = config("gsdf", small_scene, tmp_path / "g")
    setattr(cfg.train, key, value)
    with pytest.raises(ValueError):
        cfg.validate()


@pytest.mark.parametrize("method", ["sugar", "gsdf"])
@pytest.mark.parametrize("backend", ["torch-cpu", "studio-cuda"])
def test_true_interruption_resume_and_artifact_roundtrip(
    method, backend, small_scene, tmp_path, request
):
    cfg = config(method, small_scene, tmp_path / method)
    if backend == "studio-cuda":
        launches = request.getfixturevalue("studio_cuda_launches")
        cfg.train.device = "cuda"
        cfg.render.native_cuda = True
        cfg.validate()
    if method == "gsdf":
        cfg.densify.stat_start = 0
        cfg.densify.start, cfg.densify.stop, cfg.densify.interval = 1, 4, 2
        cfg.densify.gradient_threshold, cfg.densify.max_gaussians = 0.0, 25
        cfg.densify.absolute_gradients = True
    target = Trainer(cfg)
    original = target._sample

    def interrupt():
        if target.step == 1:
            raise KeyboardInterrupt
        return original()

    target._sample = interrupt
    with pytest.raises(KeyboardInterrupt):
        target.run()
    start_state = target.pipeline.model.state_dict()
    # Snapshot only the small trainable tensor whose motion is asserted below.
    watched = "vertices" if method == "sugar" else "geometry.0.parametrizations.weight.original1"
    initial = start_state[watched].detach().clone()
    resumed = Trainer(cfg, resume="latest")
    result = resumed.run()
    reopened, step = load_run(cfg.train.output)
    assert (
        step == 3 and (result.model.state_dict()[watched] - initial).abs().max() > 1e-7
    )
    sample = result.data.sample(0, result.model.device)
    actual = reopened.render(sample["camera"])
    torch.testing.assert_close(actual.rgb, result.render(sample["camera"]).rgb)
    artifact = result.save_representation(tmp_path)
    records = PlyData.read(artifact["path"])["vertex"]
    assert len(records) == result.model.count
    if method == "gsdf":
        assert 0 < result.model.count <= cfg.densify.max_gaussians
        if backend == "torch-cpu":
            assert result.model.count == 25
        assert int(result.model.joint_updates) == 2
        assert (
            len(result.model.params["latent"])
            == len(result.model.params["offsets"])
            == result.model.count
        )
        meta = SDFMesh().export(reopened, tmp_path / "learned.ply", cfg.export)
        mesh = read_mesh(meta["path"])
        assert len(mesh.faces) == meta["faces"] > 0 and np.isfinite(mesh.vertices).all()
        residual = (
            reopened.model.field(torch.as_tensor(
                mesh.vertices.copy(), device=reopened.model.device, dtype=reopened.model.means.dtype
            ))[0]
            .abs()
            .max()
        )
        assert residual < 0.003 * reopened.model.radius
    else:
        mesh = read_mesh(artifact["surface"])
        np.testing.assert_array_equal(mesh.faces, result.model.faces.cpu().numpy())
        xyz = np.column_stack([records[n] for n in "xyz"]).reshape(
            len(mesh.faces), -1, 3
        )
        expected = result.model.weights.cpu().numpy() @ mesh.vertices[mesh.faces]
        np.testing.assert_allclose(xyz, expected, atol=2e-6)
    cfg.train.output = str(tmp_path / f"uninterrupted-{method}")
    continuous = Trainer(cfg).run()
    for name, value in continuous.model.state_dict().items():
        torch.testing.assert_close(
            value, result.model.state_dict()[name], rtol=3e-5, atol=2e-6
        )
    if backend == "studio-cuda":
        if method == "sugar":
            assert {"bound_forward", "bound_backward"} <= launches
            invalid = reopened.model.state_dict()
            invalid["faces"] = invalid["faces"].clone()
            invalid["faces"][0, 0] = len(invalid["vertices"])
            with pytest.raises(ValueError, match="outside the vertex array"):
                reopened.model.load_state_dict(invalid)
        else:
            assert {"grid_forward", "grid_backward", "grid_double_backward"} <= launches
