import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from splatforge.studio.cli import main
from splatforge.studio.methods import twodgs


def test_render_depth_normals_gradient():
    projection = torch.tensor([
        [2.0, 0, 0, 0], [0, 2.5, 0, 0], [0, 0, 1.01, 1], [0, 0, -0.01, 0],
    ], dtype=torch.float64)
    view = SimpleNamespace(
        world_view_transform=torch.eye(4, dtype=projection.dtype), full_proj_transform=projection,
        image_width=7, image_height=6,
    )
    depth = torch.full((1, 6, 7), 2.0, dtype=projection.dtype, requires_grad=True)
    normals = twodgs._depth_normals(view, depth)
    expected = torch.zeros_like(normals)
    expected[1:-1, 1:-1, 2] = -1
    torch.testing.assert_close(normals, expected)
    derivative, = torch.autograd.grad(normals[2, 2, 0], depth)
    assert torch.isfinite(derivative).all() and torch.linalg.vector_norm(derivative) > 0
    assert torch.autograd.gradcheck(lambda z: twodgs._depth_normals(view, z), (depth,))


def test_2dgs_launch_arguments_checkpoint_and_export(tmp_path, monkeypatch, capsys):
    scene = tmp_path / "scene"
    (scene / "images").mkdir(parents=True)
    (scene / "sparse").mkdir()
    upstream = tmp_path / "official"
    (upstream / "gaussian_renderer").mkdir(parents=True)
    (upstream / "train.py").touch()
    run = tmp_path / "run"
    launches = []

    def launch(command, *, cwd, check, stdout=None):
        assert Path(cwd) == upstream and check
        action, payload, directory, _ = command[-4:]
        config = json.loads(payload)
        assert config["render"]["normals"] == "studio"
        assert config["train"]["steps"] == 3 and config["data"]["source"] == str(scene)
        training = Path(directory)
        launches.append(action)
        if action == "train":
            model = twodgs._gaussian_file(training, 3)
            model.parent.mkdir(parents=True)
            model.write_text("input test model", encoding="utf-8")
            (training / "chkpnt3.pth").write_bytes(b"checkpoint")
        else:
            assert config["export"]["voxel_size"] == 0.02
            mesh = training / "train" / "ours_3" / "fuse_post.ply"
            mesh.parent.mkdir(parents=True)
            mesh.touch()

    monkeypatch.setattr(twodgs.subprocess, "run", launch)
    main(["train", "2dgs", "--backend", "2dgs-cuda", "--data", str(scene), "--output", str(run), "--steps", "3",
          "--set", f"data.source_root={json.dumps(str(upstream))}"])
    main(["train", "--output", str(run), "--resume", "latest"])
    assert launches == ["train"]
    with pytest.raises(ValueError, match="original 2DGS"):
        main(["train", "--output", str(run), "--resume", "latest", "--steps", "4"])
    main(["export", "--run", str(run), "--kind", "gaussians"])
    assert json.loads(capsys.readouterr().out)["exporter"] == "gaussians"
    main(["export", "--run", str(run), "--kind", "mesh", "--set", "export.voxel_size=0.02"])
    assert json.loads(capsys.readouterr().out)["exporter"] == "tsdf-open3d"
    assert launches == ["train", "mesh"]
