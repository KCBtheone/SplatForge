import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from splatforge.studio.cli import main
from splatforge.studio.methods import gsdf, softgs, stochastic, sugar
from splatforge.studio.methods._gsdf_runtime import _normal_loss
from splatforge.studio.methods._sugar_runtime import _bound_centers


def test_sof_edge_magnitude_and_gradient():
    row, col = torch.meshgrid(
        torch.arange(5, dtype=torch.double), torch.arange(6, dtype=torch.double), indexing="ij",
    )
    image = torch.stack((row, 2 * col, row * 0), dim=-1).requires_grad_()
    edges = stochastic._edge_magnitude(image)
    expected = torch.zeros_like(edges)
    expected[1:-1, 1:-1] = 6
    torch.testing.assert_close(edges, expected)
    assert torch.autograd.gradcheck(stochastic._edge_magnitude, (image,))


def test_gggs_normals_mask_and_depth_gradient():
    view = SimpleNamespace(Fx=8.0, Fy=7.0, Cx=3.0, Cy=2.0)
    depth = torch.full((1, 6, 7), 1.5, dtype=torch.double)
    depth[0, 3, 2] = 0
    depth.requires_grad_()
    normals, valid = stochastic._gggs_normals(view, depth)
    assert int(valid.sum()) == 15
    assert not valid[:, 3, 2].item() and not valid[:, 2, 2].item()
    torch.testing.assert_close(normals[:, valid[0]].T, depth.new_tensor([0, 0, -1]).expand(15, 3))
    weights = torch.linspace(0.5, 1.5, normals.numel(), dtype=depth.dtype).view_as(normals)
    gradient, = torch.autograd.grad((normals * weights * valid).sum(), depth)
    assert gradient.isfinite().all() and gradient.norm() > 0
    assert not gradient[0, 3, 2]


def test_sugar_binding_moves_with_mesh():
    vertices = torch.tensor([[0., 0., 2.], [3., 0., 2.], [0., 3., 2.], [3., 3., 2.]],
                            dtype=torch.double, requires_grad=True)
    faces = torch.tensor([[0, 1, 2], [1, 3, 2]])
    barycentric = vertices.new_tensor([[1/3, 1/3, 1/3], [1/2, 1/4, 1/4]])
    bound = _bound_centers(vertices, faces, barycentric)
    torch.testing.assert_close(bound[:2], vertices.new_tensor([[1., 1., 2.], [.75, .75, 2.]]))
    assert torch.autograd.gradcheck(lambda v: _bound_centers(v, faces, barycentric), (vertices,))
    moved = vertices + vertices.new_tensor([0., 0., .5])
    torch.testing.assert_close(_bound_centers(moved, faces, barycentric)[:, 2], moved.new_full((4,), 2.5))


def test_gsdf_both_normal_directions_and_empty_rays():
    gs = torch.tensor([[1., 0., .5], [.3, 1., 0.]], dtype=torch.double, requires_grad=True)
    sdf = torch.tensor([[-.8, .2, -.4], [.2, .4, .75]], dtype=torch.double, requires_grad=True)
    to_sdf = _normal_loss(sdf, gs.detach())
    to_gs = _normal_loss(gs, sdf.detach())
    torch.testing.assert_close(to_sdf, to_gs)
    torch.testing.assert_close(to_gs, _normal_loss(gs, -sdf.detach()))
    grad_gs, grad_sdf = torch.autograd.grad(to_gs + to_sdf, (gs, sdf))
    assert grad_gs.isfinite().all() and grad_gs.norm() > 0
    assert grad_sdf.isfinite().all() and grad_sdf.norm() > 0
    assert torch.autograd.gradcheck(_normal_loss, (gs, sdf))
    empty_gradient, = torch.autograd.grad(_normal_loss(gs[:0], sdf[:0].detach()), gs)
    assert torch.count_nonzero(empty_gradient) == 0


def test_softgs_color_rotation_preserves_proper_orientation():
    angle = .42
    cos, sin = np.cos(angle), np.sin(angle)
    reference = np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1.]])
    jacobian = (reference @ np.diag([1.25, .8, 1.1]))[None]
    rotation = softgs._color_rotation(jacobian, np.eye(3)[None], np.log([[.12, .08, .03]]))
    np.testing.assert_allclose(rotation[0], reference, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(rotation), 1.)


@pytest.mark.parametrize("recipe", (stochastic.SOF, stochastic.GGGS))
def test_stochastic_cli_routes_to_matching_checkout(recipe, tmp_path, monkeypatch, capsys):
    source, checkout, run = (tmp_path / name for name in ("scene", "code", "run"))
    (source / "images").mkdir(parents=True)
    (source / "sparse" / "0").mkdir(parents=True)
    checkout.mkdir()
    (checkout / "train.py").touch()
    (checkout / recipe.mesh_script).touch()
    actions = []

    def launch(command, *, cwd, check, stdout):
        method, action, payload, directory = command[-4:]
        assert method == recipe.name and Path(cwd) == checkout and check
        config = json.loads(payload)
        assert config["render"] == {"backend": f"{method}-cuda", "geometry": "studio"}
        assert config["train"]["regularization_from"] == 1
        actions.append(action)
        training = Path(directory)
        artifact = (stochastic._model_path(training, 3) if action == "train"
                    else training / recipe.mesh_output.format(step=3))
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text("test product", encoding="utf-8")

    monkeypatch.setattr(stochastic.subprocess, "run", launch)
    main(["train", recipe.name, "--backend", f"{recipe.name}-cuda", "--data", str(source), "--output", str(run), "--steps", "3",
          "--set", f"data.source_root={json.dumps(str(checkout))}", "--set", "train.regularization_from=1"])
    main(["train", "--output", str(run), "--resume", "latest"])
    main(["export", "--run", str(run), "--kind", "mesh"])
    assert json.loads(capsys.readouterr().out)["exporter"] == "tetrahedra"
    assert actions == ["train", "mesh"]


def test_gsdf_requires_both_branch_outputs(tmp_path, monkeypatch, capsys):
    source, checkout, run = (tmp_path / name for name in ("scene", "code", "run"))
    (source / "images").mkdir(parents=True)
    sparse = source / "sparse" / "0"
    sparse.mkdir(parents=True)
    for filename in ("images.bin", "cameras.bin", "points3D.bin"):
        (sparse / filename).touch()
    scripts = checkout / "instant_nsr" / "systems"
    scripts.mkdir(parents=True)
    (scripts / "neus.py").touch()
    profile = checkout / "profile.yaml"
    profile.write_text("system: {}\n", encoding="utf-8")

    def launch(config, training, action, mesh=""):
        if action == "mesh":
            assert config.export.mesh_resolution == 64
            Path(mesh).write_text("test mesh", encoding="utf-8")
            return
        assert config.train.gaussian_warmup == 2 and config.train.steps == 3
        model, weights, neural_sdf = gsdf._products(config, training)
        assert model.parent.name == "iteration_5"
        model.parent.mkdir(parents=True)
        for path in (model, weights, neural_sdf):
            path.write_text("test product", encoding="utf-8")

    monkeypatch.setattr(gsdf, "_launch", launch)
    main(["train", "gsdf", "--backend", "gsdf-cuda", "--data", str(source), "--output", str(run), "--steps", "3",
          "--set", f"data.source_root={json.dumps(str(checkout))}",
          "--set", f"data.profile={json.dumps(str(profile))}", "--set", "train.gaussian_warmup=2"])
    main(["export", "--run", str(run), "--kind", "gaussians"])
    model = json.loads(capsys.readouterr().out)
    assert model["exporter"] == "scaffold-gs" and Path(model["weights"]).is_file()
    main(["export", "--run", str(run), "--kind", "mesh", "--set", "export.mesh_resolution=64"])
    assert Path(json.loads(capsys.readouterr().out)["path"]).name == "mesh-64.ply"


def test_sugar_cli_requires_mesh_and_original_gaussians(tmp_path, monkeypatch, capsys):
    scene, checkout, checkpoint, run = (tmp_path / name for name in ("scene", "code", "3dgs", "run"))
    (scene / "images").mkdir(parents=True)
    (checkout / "sugar_trainers").mkdir(parents=True)
    (checkout / "sugar_trainers" / "refine.py").touch()
    initial = checkpoint / "point_cloud" / "iteration_7" / "point_cloud.ply"
    initial.parent.mkdir(parents=True)
    initial.touch()
    (checkpoint / "cameras.json").touch()
    mesh = tmp_path / "surface.ply"
    mesh.touch()

    def launch(command, *, cwd, check):
        assert Path(cwd) == checkout and check
        payload = json.loads(command[-2])
        assert payload["data"]["surface"] == str(mesh)
        assert payload["data"]["gaussians_per_triangle"] == 6
        (Path(command[-1]) / "gaussians.ply").write_text("test Gaussian model", encoding="utf-8")

    monkeypatch.setattr(sugar.subprocess, "run", launch)
    main(["train", "sugar", "--backend", "sugar-cuda", "--data", str(scene), "--output", str(run), "--steps", "3",
          "--set", f"data.source_root={json.dumps(str(checkout))}",
          "--set", f"data.checkpoint={json.dumps(str(checkpoint))}", "--set", f"data.surface={json.dumps(str(mesh))}",
          "--set", "data.initial_iteration=7", "--set", "data.gaussians_per_triangle=6"])
    main(["export", "--run", str(run), "--kind", "gaussians"])
    assert json.loads(capsys.readouterr().out)["exporter"] == "surface-gaussians"
