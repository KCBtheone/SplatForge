"""Exercise the release entry points on an isolated, bounded three-view scene."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch
from plyfile import PlyData

from splatforge.studio.cli import main
from splatforge.studio.demo import make_demo
from splatforge.studio.trainer import load_run


class AuthorImports:
    forbidden = {
        "gaussian_renderer",
        "diff_gaussian_rasterization",
        "diff_surfel_rasterization",
        "diff_quadratic_rasterization",
        "simple_knn",
        "gsplat",
        "sugar_trainers",
        "instant_nsr",
        "softgs",
        "pagas",
        "tetra_triangulation",
    }

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in self.forbidden:
            raise AssertionError(f"Independent backend imported {fullname}")
        return None


@pytest.fixture
def isolated_scene(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    scene = make_demo(tmp_path / "input", width=17, height=13, points=24, views=3)
    monkeypatch.setattr(sys, "meta_path", [AuthorImports(), *sys.meta_path])

    def unexpected(*args, **kwargs):
        raise AssertionError("Unexpected external training or export process")

    monkeypatch.setattr(subprocess, "run", unexpected)
    return scene


def train(name, scene, run, steps, resume=False, *, device="cpu", native_cuda=False):
    argv = [
        "train",
        name,
        "--data",
        str(scene),
        "--output",
        str(run),
        "--steps",
        str(steps),
        "--device",
        device,
        "--set",
        "train.seed=17",
        "--set",
        "data.downscale=1",
        "--set",
        "train.checkpoint_every=1",
        "--set",
        "train.export_on_finish=false",
        "--set",
        "model.opacity=0.65",
    ]
    if name != "milo":
        argv += ["--set", "loss.geometric_start=0"]
    if native_cuda:
        argv += ["--set", "render.native_cuda=true"]
    if resume:
        argv += ["--resume", "latest"]
    main(argv)


@pytest.mark.parametrize("name", ["qgs", "2dgs", "sof", "gggs", "gof", "milo"])
def test_resume_matches_uninterrupted_through_cli(name, isolated_scene, tmp_path):
    split, uninterrupted = tmp_path / "split", tmp_path / "uninterrupted"
    train(name, isolated_scene, split, 1)
    before, step = load_run(split)
    assert step == 1
    train(name, isolated_scene, split, 3, resume=True)
    train(name, isolated_scene, uninterrupted, 3)
    restored, step = load_run(split)
    full, full_step = load_run(uninterrupted)
    assert step == full_step == 3
    sample = restored.data.sample(1)
    with torch.no_grad():
        a, b = restored.render(sample["camera"]), full.render(sample["camera"])
        for field in ("rgb", "depth", "alpha", "normals"):
            torch.testing.assert_close(
                getattr(a, field), getattr(b, field), rtol=2e-4, atol=1e-5
            )
    assert (restored.model.means - before.model.means).abs().max().item() > 0
    assert torch.isfinite(a.depth).all() and a.alpha.max().item() > 0
    main(["export", "--run", str(split), "--kind", "gaussians"])
    report = json.loads((split / "export.json").read_text())
    rows = PlyData.read(report["path"])["vertex"].data
    assert len(rows) == restored.model.count
    assert all(np.isfinite(rows[k]).all() for k in rows.dtype.names)
    scales = [k for k in rows.dtype.names if k.startswith("scale_")]
    assert len(scales) == {"qgs": 6, "2dgs": 2}.get(name, 3)
    main(
        [
            "eval",
            "--run",
            str(split),
            "--split",
            "train",
            "--output",
            str(split / "train_views.json"),
        ]
    )
    metrics = json.loads((split / "train_views.json").read_text())
    assert metrics["views"] >= 1 and np.isfinite(metrics["metrics"]["psnr"])

    if name == "gof":
        from splatforge.studio.methods.gof_mesh import GOFField, camera_pivots

        scene = restored.gaussian_view()
        cameras = restored.filter_cameras
        points, _, _ = camera_pivots(scene, cameras, restored.config.export)
        occupancy = GOFField(scene, cameras, restored.config, restored.ops)(points)
        assert occupancy.amin() > restored.config.export.level
        with pytest.raises(ValueError, match="GOF level set has no supported triangles"):
            main(["export", "--run", str(split), "--kind", "mesh"])
    if name == "milo":
        with pytest.raises(ValueError, match="mesh"):
            main(["export", "--run", str(split), "--kind", "mesh"])


@pytest.mark.parametrize("name", ["qgs", "2dgs", "sof", "gggs"])
def test_studio_cuda_surface_train_resume_and_export(name, studio_cuda_launches, isolated_scene, tmp_path):
    split, reference = tmp_path / "native", tmp_path / "continuous"
    train(name, isolated_scene, split, 1, device="cuda", native_cuda=True)
    train(name, isolated_scene, split, 2, resume=True, device="cuda", native_cuda=True)
    # Keep the numerical path fixed for the CUDA restart comparison.
    train(name, isolated_scene, reference, 2, device="cuda", native_cuda=(name in ("qgs", "gggs", "sof")))
    native, step = load_run(split)
    continuous, continuous_step = load_run(reference)
    assert step == continuous_step == 2 and native.config.render.native_cuda
    sample = native.data.sample(1, native.model.device)
    with torch.no_grad():
        a = native.render(sample["camera"])
        b = continuous.render(sample["camera"])
        if name != "qgs":
            native.renderer.config.native_cuda = False
            same_state = native.render(sample["camera"])
            native.renderer.config.native_cuda = True
        # Near-zero orientation gradients can diverge under Adam on isotropic splats.
        for field in ("rgb", "depth", "alpha", "normals"):
            actual = getattr(a, field)
            if name != "qgs":
                # SOF's CUDA crossing uses sequential float32 transmittance.
                if name == "sof" and field in ("depth", "alpha"):
                    torch.testing.assert_close(actual, getattr(same_state, field), rtol=3e-4, atol=5e-5)
                else:
                    torch.testing.assert_close(actual, getattr(same_state, field), rtol=3e-5, atol=2e-6)
            torch.testing.assert_close(actual, getattr(b, field), rtol=3e-4, atol=5e-5)
    assert a.alpha.max() > 0
    main(["export", "--run", str(split), "--kind", "gaussians"])
    report = json.loads((split / "export.json").read_text())
    assert len(PlyData.read(report["path"])["vertex"].data) == native.model.count
    if name == "qgs":
        main(["eval", "--run", str(split), "--split", "train", "--device", "cpu"])
    if name == "sof":
        assert {"solid_blend_order", "solid_field_forward"} <= studio_cuda_launches
    assert {"surface_forward", "surface_backward"} <= studio_cuda_launches


def test_wrong_backend_cannot_replace_saved_run(isolated_scene, tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    original = "method: qgs\nrender: {backend: qgs-cuda}\n"
    (output / "config.yaml").write_text(original)
    with pytest.raises(ValueError, match="existing run"):
        train("qgs", isolated_scene, output, 1)
    assert (output / "config.yaml").read_text() == original


def test_milo_mesh_stage_gradient_resume_and_export(isolated_scene, tmp_path):
    """Enter the mesh update boundary directly on a tiny development fixture."""
    from splatforge.studio.config import load_config
    from splatforge.studio.methods import methods
    from splatforge.studio.milo_export import MILoExporter

    settings = load_config(
        method="milo",
        overrides=[
            f"data.source={json.dumps(str(isolated_scene))}",
            "train.device=cpu",
            "data.downscale=1",
            "milo.pivot_gaussians=16",
            "model.opacity=0.65",
        ],
    )
    recipe = methods.get("milo")
    p = recipe.make_pipeline(settings)
    opt = torch.optim.Adam(p.parameter_groups(), eps=1e-15)
    with pytest.raises(ValueError):
        MILoExporter().export(p, tmp_path / "premature.ply", settings.export)
    gaussian_count = p.model.count
    p.after_step(8000, opt)
    assert p.model.count == gaussian_count
    assert len(p.mesh_state.pivot_ids) == min(16, gaussian_count)
    assert p.mesh_state.radius_factor(gaussian_count, len(p.mesh_state.pivot_ids)) >= 1.5
    assert p.mesh_state.active
    value, terms, _ = p.training_loss(p.data.sample(1), 8000)
    value.backward()
    grad = p.mesh_state.raw_sdf.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
    opt.step()
    p.after_step(8001, opt)
    restored = recipe.make_pipeline(settings)
    restored.load_state_dict(p.state_dict())
    assert restored.completed_step == 8001
    torch.testing.assert_close(restored.mesh_state.raw_sdf, p.mesh_state.raw_sdf)
    result = MILoExporter().export(
        restored, tmp_path / "optimized.ply", settings.export
    )
    mesh = PlyData.read(result["path"])
    assert len(mesh["face"].data) == result["faces"] > 0
    assert len(mesh["vertex"].data) == result["vertices"]
    print(
        f"MILo phase fixture: sdf grad {float(grad.norm()):.6g}, {result['faces']} faces"
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires CUDA device for cross-device comparison",
)
@pytest.mark.parametrize("name", ["2dgs", "qgs", "gggs", "sof", "gof", "milo"])
def test_cpu_cuda_render_and_weighted_vjp(name, isolated_scene):
    from splatforge.studio.config import load_config
    from splatforge.studio.methods import methods

    def evaluate(device, initial_state=None):
        config = load_config(
            method=name,
            overrides=[
                f"data.source={json.dumps(str(isolated_scene))}",
                f"train.device={device}",
                "data.downscale=1",
                "model.opacity=.71",
            ],
        )
        pipeline = methods.get(name).make_pipeline(config)
        if initial_state is not None:
            pipeline.model.load_state_dict(initial_state)
        cam = pipeline.data.sample(2, device)["camera"]
        image = pipeline.render(cam)
        rng = torch.Generator(device="cpu").manual_seed(290)
        maps = (image.rgb, image.depth, image.alpha)
        objective = sum(
            (t * torch.randn(t.shape, generator=rng).to(t)).mean() for t in maps
        )
        params = pipeline.model.params
        names = ["means", "log_scales", "opacity_logits", "quats"]
        names.append("sh" if "sh" in params else "sh_dc")
        parameters = [params[n] for n in names]
        grads = torch.autograd.grad(objective, parameters)
        return [t.detach().cpu() for t in maps], [t.detach().cpu() for t in grads], pipeline.model.state_dict()

    cpu, cpu_grads, initial_state = evaluate("cpu")
    cuda, cuda_grads, _ = evaluate("cuda", initial_state)
    for a, b in zip(cpu, cuda):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=8e-4)
    for a, b in zip(cpu_grads, cuda_grads):
        assert a.isfinite().all() and b.isfinite().all()
        assert (a - b).norm() <= 1e-5 + 0.003 * a.norm()


@pytest.mark.parametrize("name", ["qgs", "sof"])
def test_first_preview_checkpoint_loss_schedule(name, isolated_scene, tmp_path):
    import yaml
    from splatforge.studio.config import load_config
    from splatforge.studio.trainer import check_resume_configuration

    cfg = load_config(
        method=name, overrides=[f"data.source={json.dumps(str(isolated_scene))}"]
    )
    old = cfg.to_dict()
    old["render"].pop("native_cuda")
    for key in ("normal_start", "solid_opacity", "solid_extent", "smoothness"):
        old["loss"].pop(key)
    old["loss"]["geometric_start"] = 2
    old["loss"]["normal"] = 0.07
    file = tmp_path / "first-preview.yaml"
    file.write_text(yaml.safe_dump(old))
    restored = load_config(file)
    assert restored.loss.normal_start is None and restored.loss.geometric_start == 2
    if name == "sof":
        assert restored.loss.smoothness == 0.07
        assert (
            restored.loss.normal
            == restored.loss.solid_extent
            == restored.loss.solid_opacity
            == 0
        )
    check_resume_configuration(restored, old)
    restored.render.native_cuda = True
    with pytest.raises(ValueError, match="resume configuration changes"):
        check_resume_configuration(restored, old)
