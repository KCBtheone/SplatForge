import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from splatforge.studio.cli import main
from splatforge.studio.methods import qgs


def test_qgs_camera_points_normals_and_depth_gradients():
    view = SimpleNamespace(image_width=7, image_height=6, cam_intr=(6, 5, 2, 3))
    depth = torch.full((1, 6, 7), 2.0, dtype=torch.float64, requires_grad=True)
    normals, points = qgs._surface_normals(view, depth)
    torch.testing.assert_close(points[0, 0], torch.tensor([-0.5, -1., 2.], dtype=depth.dtype))
    expected = torch.zeros_like(normals)
    expected[1:-1, 1:-1, 2] = -1
    torch.testing.assert_close(normals, expected)
    assert torch.autograd.gradcheck(lambda z: qgs._surface_normals(view, z), (depth,))
    derivative, = torch.autograd.grad(normals[3, 2, 0] + points[2, 1, 0], depth)
    assert torch.isfinite(derivative).all() and derivative.norm() > 0


def test_qgs_cli_train_and_export(tmp_path, monkeypatch, capsys):
    scene, upstream, run = (tmp_path / name for name in ("scene", "official", "run"))
    (scene / "images").mkdir(parents=True)
    (scene / "sparse" / "0").mkdir(parents=True)
    (upstream / "config").mkdir(parents=True)
    (upstream / "config" / "base.yaml").touch()
    (upstream / "train.py").touch()
    (upstream / "render.py").touch()
    actions = []

    def launch(command, *, cwd, check, stdout=None):
        assert Path(cwd) == upstream and check
        action, payload, directory = command[-3:]
        config = json.loads(payload)
        assert config["render"]["normals"] == "studio"
        assert config["train"]["steps"] == 3
        assert config["data"]["source"] == str(scene)
        actions.append(action)
        training = Path(directory)
        model = qgs._model_path(training, 3)
        if action == "train":
            model.parent.mkdir(parents=True)
            model.write_text("test Gaussian model", encoding="utf-8")
        else:
            mesh = training / "train" / "ours_3" / "fuse_post.ply"
            mesh.parent.mkdir(parents=True)
            mesh.write_text("test mesh", encoding="utf-8")

    monkeypatch.setattr(qgs.subprocess, "run", launch)
    main(["train", "qgs", "--backend", "qgs-cuda", "--data", str(scene), "--output", str(run), "--steps", "3",
          "--set", f"data.source_root={json.dumps(str(upstream))}"])
    main(["train", "--output", str(run), "--resume", "latest"])
    with pytest.raises(ValueError, match="Interrupted runs"):
        main(["train", "--output", str(run), "--resume", "latest", "--steps", "4"])
    main(["export", "--run", str(run), "--kind", "gaussians"])
    assert json.loads(capsys.readouterr().out)["exporter"] == "qgs-gaussians"
    main(["export", "--run", str(run), "--kind", "mesh"])
    assert Path(json.loads(capsys.readouterr().out)["path"]).name == "fuse_post.ply"
    assert actions == ["train", "mesh"]
