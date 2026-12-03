import json
from pathlib import Path

import numpy as np
import pytest
import torch

from splatforge.studio.cli import main
from splatforge.studio.config import load_config
from splatforge.studio.methods import pagas


def test_fixed_context_supervision_and_mask_boundary_gradient():
    from splatforge.studio.cameras import Camera
    from splatforge.studio.methods import pixel_refinement as pixel

    size = 15
    camera = Camera(torch.eye(3), torch.eye(4), size, size)
    xyz = torch.tensor([[2.25, 3.5, 1.0], [1.0, 1.0, -1.0]])
    support = pixel._context_support(xyz, camera, camera.K, (size, size))
    assert set(map(tuple, support.nonzero().tolist())) == {
        (3, 2), (3, 3), (4, 2), (4, 3)
    }
    rgb = torch.zeros(size, size, 3)
    valid = torch.ones(size, size, dtype=torch.bool)
    valid[7, 7] = False
    weights = pixel._texture_weights(rgb, valid)
    assert weights[0:2].min() == 1 and weights[5:10, 5:10].min() == 1
    assert weights[2, 2] == 0 and weights[4, 7] == 0
    prediction = torch.full_like(rgb, 0.1, requires_grad=True)
    loss = pixel._photo_loss(prediction, rgb, torch.ones_like(weights), weights)
    loss.backward()
    assert prediction.grad[0, 0].norm() > prediction.grad[3, 3].norm()


@pytest.mark.parametrize("trailing_channel", [False, True])
def test_pagas_pixel_centers_and_depth_gradient(trailing_channel):
    dtype = torch.float64
    mask = torch.tensor([[[True, False, True], [False, True, False]]])
    if trailing_channel:
        mask = mask.unsqueeze(-1)
    depth = torch.tensor([1.4, 1.9, 2.1], dtype=dtype, requires_grad=True)
    calibration = torch.tensor([[[125, 0, 1.1], [0, 96, 1.6], [0, 0, 1]]], dtype=dtype)
    pixels = torch.tensor([[0.5, 0.5, 1], [2.5, 0.5, 1], [1.5, 1.5, 1]], dtype=dtype)
    rays = torch.linalg.solve(calibration[0], pixels.T).T
    weights = torch.tensor([[0.5, -0.1, 0.7], [-2, 3, 1], [4, 2, -1]], dtype=dtype)

    points = pagas._splat_centers(depth, mask, calibration)
    torch.testing.assert_close(points, depth[:, None] * rays)
    derivative, = torch.autograd.grad(points, depth, weights)
    torch.testing.assert_close(derivative, (rays * weights).sum(-1))
    assert torch.autograd.gradcheck(lambda z: pagas._splat_centers(z, mask, calibration), (depth,))


def test_pagas_empty_mask_preserves_depth_autograd():
    depth = torch.empty(0, requires_grad=True)
    points = pagas._splat_centers(depth, torch.zeros((1, 2, 1), dtype=torch.bool), torch.eye(3))
    assert points.shape == (0, 3)
    points.sum().backward()
    assert depth.grad is not None and depth.grad.numel() == 0


def _run_directory(tmp_path):
    scene = tmp_path / "scene"
    (scene / "images").mkdir(parents=True)
    prior = scene / "depth_init"
    prior.mkdir()
    np.savez(prior / "000000.npz", np.ones((2, 3), dtype=np.float32))
    upstream = tmp_path / "PAGaS checkout"
    (upstream / "pagas").mkdir(parents=True)
    (upstream / "train.py").touch()
    (upstream / "pagas" / "splat_ops.py").touch()
    return scene, upstream, tmp_path / "run"


def test_pagas_cli_launch_export_and_resume(tmp_path, monkeypatch, capsys):
    scene, upstream, run = _run_directory(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")
    launches = []

    def launch(command, *, cwd, env, check):
        launches.append(command)
        assert cwd == upstream and check and env["CUDA_VISIBLE_DEVICES"] == "5"
        configuration = load_config(Path(command[-1]))
        assert configuration.data.source == str(scene)
        assert configuration.data.scale_factors == [1] and configuration.train.steps == 3
        assert configuration.render.projection == "upstream"
        target = Path(configuration.train.output) / "refinement"
        (target / "depth").mkdir(parents=True)
        (target / "views.cfg").write_text("000000.png\n000001.png\n", encoding="utf-8")
        np.savez(target / "depth" / "000000.npz", np.ones((2, 3), dtype=np.float32))

    monkeypatch.setattr(pagas.subprocess, "run", launch)
    main(["methods", "--json"])
    assert any(row["name"] == "pagas" and row["requires_depth_prior"] for row in json.loads(capsys.readouterr().out))
    main([
        "train", "pagas", "--backend", "pagas-gsplat", "--data", str(scene), "--output", str(run), "--steps", "3",
        "--device", "cuda:1", "--set", f"data.source_root={json.dumps(str(upstream))}",
        "--set", "data.scale_factors=[1]", "--set", "render.projection=upstream",
    ])
    main(["train", "--output", str(run), "--resume", "latest"])
    assert len(launches) == 1
    with pytest.raises(ValueError, match="original PAGaS"):
        main(["train", "--output", str(run), "--resume", "latest", "--steps", "4"])
    main(["export", "--run", str(run)])
    result = json.loads(capsys.readouterr().out)
    assert result == {"exporter": "depth", "path": str(run / "refinement" / "depth"), "views": 1}


def test_pagas_incomplete_write_is_a_pending_view(tmp_path):
    depths = tmp_path / "depth"
    depths.mkdir()
    np.savez(depths / "000000.npz", np.ones((2, 3), dtype=np.float32))
    (depths / "000001.npz").write_bytes(b"PK\x03\x04")
    assert pagas._first_pending_view([0, 1, 2], tmp_path) == 1
    np.savez(depths / "000002.npz", np.ones((2, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="missing depth before a completed view"):
        pagas._first_pending_view([0, 1, 2], tmp_path)
