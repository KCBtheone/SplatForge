import json

import numpy as np
from PIL import Image
import pytest
import torch

from splatforge.studio.ambisur_tnt import train as trainer
from splatforge.studio.ambisur_tnt.data import FrameCache, View
from splatforge.studio.ambisur_tnt.objectives import roundtrip
from splatforge.studio.ambisur_tnt.recipe import Recipe
from splatforge.studio.ambisur_tnt.render import Geometry, render
from splatforge.studio.cli import main
from splatforge.studio.config import load_config


def _view(device, shift=0.0):
    return View(0, "example", None, 35, 29, 28.0, 30.0, torch.eye(3, device=device),
                torch.tensor([-shift, 0.0, 0.0], device=device),
                torch.tensor([shift, 0.0, 0.0], device=device))


def test_tnt_frame_cache_respects_free_memory(tmp_path, monkeypatch):
    for free in (9 << 30, 16 << 30, 32 << 30):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 32 << 30))
        cache = FrameCache(tmp_path, Recipe(), torch.device("cuda"))
        assert cache.budget <= free // 3
        if free >= 16 << 30:
            assert 383*978*542*(3+5+16) <= cache.budget <= 6 << 30


def test_legacy_priors_use_colmap_depth_scale(tmp_path):
    alignment = tmp_path / "sparse_da3_aligned" / "0"
    alignment.mkdir(parents=True)
    (alignment / "trans.json").write_text('{"scale": 0.35}', encoding="utf-8")
    view = _view(torch.device("cpu"))
    view.image = tmp_path / "scene.jpg"
    for directory, value in (("estimated_depths", 10.0), ("estimated_confs", 1.0)):
        path = tmp_path / directory
        path.mkdir()
        np.save(path / "scene.jpg.npy", np.full((4, 4), value, dtype=np.float32))
    cache = FrameCache(tmp_path, Recipe(), torch.device("cpu"))
    depth, valid = cache.get(view, "prior")
    torch.testing.assert_close(depth, torch.full_like(depth, 3.5))
    assert valid.all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_plane_compositing_and_adjoint():
    pytest.importorskip("triton")
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(22)
    randn = lambda *shape: torch.randn(shape, device=device, generator=rng)
    params = dict(means=randn(36, 3) * 0.14 + torch.tensor([0, 0, 2.0], device=device),
                  log_scale=torch.tensor([-2.5, -2.2, -4.5], device=device).repeat(36, 1),
                  quat=torch.tensor([1.0, 0, 0, 0], device=device).repeat(36, 1),
                  opacity=randn(36, 1))
    rgb = torch.rand((36, 3), device=device, generator=rng)
    labels = torch.arange(36, device=device) % 3 == 0

    def evaluate(backend):
        values = {key: tensor.detach().clone().requires_grad_() for key, tensor in params.items()}
        color = rgb.detach().clone().requires_grad_()
        output = render(Geometry.from_parameters(values), _view(device), Recipe(white_background=True),
                        colors=color, labels=labels, ray_weight=0.01, observe=True, absolute_stats=True,
                        backend=backend)
        loss = (0.5 * output.rgb.square().mean() + 0.003 * output.depth.square().mean()
                + 0.02 * output.normals.square().mean())
        loss.backward()
        return {
            **{key: getattr(output, key).detach()
               for key in ("rgb", "depth", "normals", "observed", "alpha", "uncertainty")},
            **{key: value.grad for key, value in values.items()},
            "color": color.grad,
            "absolute centers": output.absolute.grad,
        }

    expected, actual = evaluate("torch"), evaluate("cuda")
    for key, reference in expected.items():
        torch.testing.assert_close(actual[key], reference, rtol=0.003, atol=0.00005, msg=key)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_depth_roundtrip_adjoint():
    pytest.importorskip("triton")
    device = torch.device("cuda")
    source, target = _view(device), _view(device, shift=0.21)
    rng = torch.Generator(device=device).manual_seed(12)
    depth1, depth2 = 2 + 0.02 * torch.rand((2, source.height, source.width), device=device, generator=rng)

    def evaluate(accelerated):
        first, second = [image.detach().clone().requires_grad_() for image in (depth1, depth2)]
        residual, mask = roundtrip(source, target, first, second, accelerated=accelerated)
        residual[mask].square().sum().backward()
        return residual, mask, first.grad, second.grad

    reference, actual = evaluate(False), evaluate(True)
    for found, expected in zip(actual, reference):
        torch.testing.assert_close(found, expected, rtol=0.004, atol=0.00005)


def test_scene_options_use_tnt_presets():
    config = load_config(method="ambisur-tnt", overrides=["data.source=/data/Caterpillar"])
    assert config.effective_recipe().sh_weight == 0
    assert config.effective_recipe().tsdf_truncation == 1
    assert config.effective_recipe().clusters == 2

    config.data.scene = "meetingroom"
    assert config.effective_recipe().sh_low_quantile == pytest.approx(0.2)
    assert config.effective_recipe().sh_decay == 1


def test_studio_train_resume_and_export_gaussians(tmp_path, monkeypatch, capsys):
    scene = tmp_path / "Barn"
    images = scene / "images"
    sparse = scene / "sparse" / "0"
    depths = scene / "estimated_depths"
    confidence = scene / "estimated_confs"
    for folder in (images, sparse, depths, confidence):
        folder.mkdir(parents=True)
    width = 16
    (sparse / "cameras.txt").write_text("1 PINHOLE 16 16 18 18 8 8\n", encoding="utf-8")
    poses = []
    for index, translation in enumerate((-0.1, 0.1), start=1):
        name = f"{index:02d}.png"
        poses.append(f"{index} 1 0 0 0 {translation} 0 0 1 {name}\n\n")
        Image.new("RGB", (width, width), "gray").save(images / name)
        np.save(depths / f"{name}.npy", np.full((width, width), 2, dtype=np.float32))
        np.save(confidence / f"{name}.npy", np.ones((width, width), dtype=np.float32))
    (sparse / "images.txt").write_text("".join(poses), encoding="utf-8")
    seed = scene / "seed.ply"
    seed.write_text(
        "ply\nformat ascii 1.0\nelement vertex 4\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        "-0.1 -0.1 2 128 128 128\n0.1 -0.1 2 128 128 128\n"
        "-0.1 0.1 2 128 128 128\n0.1 0.1 2 128 128 128\n",
        encoding="utf-8",
    )
    run = tmp_path / "training-run"
    create = [
        "train", "ambisur-tnt", "--data", str(scene), "--output", str(run),
        "--device", "cpu", "--backend", "torch", "--steps", "3",
        "--set", f"data.initial_ply={json.dumps(str(seed))}",
        "--set", "data.downscale=1", "--set", "train.checkpoint_every=1",
        "--set", "train.export_on_finish=false",
        "--set", "recipe={depth_from: 0, geometry_from: 0, patch_samples: 32}",
    ]
    save = trainer.save_checkpoint

    def interrupt_after_first_checkpoint(path, state):
        save(path, state)
        raise RuntimeError("simulated interruption after checkpoint save")

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "save_checkpoint", interrupt_after_first_checkpoint)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            main(create)
    training = run / "training"
    assert (training / "checkpoint_1.pt").is_file()
    assert not (training / "point_cloud.ply").exists()
    capsys.readouterr()

    main(["train", "--output", str(run), "--resume", "latest"])
    assert "step 2/3" in capsys.readouterr().out
    record = json.loads((training / "run.json").read_text(encoding="utf-8"))
    assert record["cameras"] == 2
    assert record["gaussians"] == 4
    assert record["recipe"]["max_abs_splits"] == 100_000
    assert (training / "checkpoint_3.pt").is_file()

    main(["export", "--run", str(run), "--kind", "gaussians"])
    exported = json.loads(capsys.readouterr().out)
    assert exported == {"exporter": "gaussians", "path": str(training / "point_cloud.ply")}
