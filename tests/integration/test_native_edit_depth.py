"""Small reference cases for native pixel-depth refinement and editable SoftGS."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import pytest
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import torch

from splatforge.mesh.formats import read_mesh
from splatforge.mesh.io import write_mesh
from splatforge.studio.cameras import Camera
from splatforge.studio.cli import main
from splatforge.studio.methods import pagas, softgs
from splatforge.studio.methods.pixel_refinement import refine_view
from splatforge.studio.methods.soft_deform import Atlas, _model, _sh_basis, _sites, build, edit


def _camera(dx=0.0):
    K = torch.tensor([[6.0, 0.0, 4.0], [0.0, 6.0, 4.0], [0.0, 0.0, 1.0]])
    pose = torch.eye(4)
    pose[0, 3] = dx
    return Camera(K, pose, 8, 8, "source.png")


@pytest.mark.parametrize("empty", ["source", "context", "behind", "far"])
def test_refinement_rejects_unsupervised_target(empty):
    v = torch.ones(8, 8)
    rgb = v[..., None].repeat(1, 1, 3)
    mask = v.bool()
    target = (_camera(), rgb, v, mask if empty != "source" else ~mask)
    other = _camera(8.0 if empty == "far" else 0.0)
    if empty == "behind":
        other.world_to_camera[2, 3] = -3
    ctx = (other, rgb, v, ~mask if empty == "context" else mask)
    with pytest.raises(ValueError, match="No (overlapping|valid)"):
        refine_view(target, [ctx], 2, [2, 1])


def _empty_sfm_scene(root):
    sparse = root / "sparse" / "0"
    sparse.mkdir(parents=True)
    for sub in ("images", "masks", "depth"):
        (root / sub).mkdir()
    (sparse / "cameras.txt").write_text("1 PINHOLE 8 8 6 6 4 4\n")
    (sparse / "points3D.txt").touch()
    names = [f"v{i}.png" for i in range(3)]
    lines = []
    y, x = np.indices((8, 8))
    for i, name in enumerate(names):
        lines.append(f"{i + 1} 1 0 0 0 {i * 0.04} 0 0 1 {name}\n\n")
        rgb = np.stack((x * 27, y * 27, (x + y + i) * 12), -1).astype(np.uint8)
        Image.fromarray(rgb).save(root / "images" / name)
        mask = np.full((8, 8), 255, np.uint8)
        mask[0, :] = 0
        Image.fromarray(mask).save(root / "masks" / name)
        np.savez(
            root / "depth" / f"v{i}.npz", np.full((8, 8), 1.6 + 0.02 * i, np.float32)
        )
    (sparse / "images.txt").write_text("".join(lines))
    return names


def test_pagas_studio_cuda_depth_update(studio_cuda_launches, tmp_path):
    scene = tmp_path / "scene"
    _empty_sfm_scene(scene)
    results = []
    for native_cuda in (False, True):
        cfg = pagas.PAGaS.default_config()
        run = tmp_path / ("native" if native_cuda else "torch")
        cfg.data.source, cfg.train.output = str(scene), str(run)
        cfg.data.depth_folder = "depth"
        cfg.data.target_view, cfg.data.scale_factors = 0, [2, 1]
        cfg.train.device, cfg.train.steps = "cuda", 2
        cfg.render.native_cuda = native_cuda
        pagas.PAGaS.train_run(cfg.validate())
        artifact = pagas.PAGaS.export_run(cfg, run)
        assert artifact["views"] == 1
        with np.load(run / "refinement" / "depth" / "000000.npz") as result:
            results.append(result["arr_0"])
    np.testing.assert_allclose(results[0], results[1], atol=2e-6, rtol=2e-6)
    assert np.all(results[1][0] == 0) and np.any(results[1][1:] != np.float32(1.6))
    assert {"pixel_forward", "pixel_backward"} <= studio_cuda_launches


def test_pagas_resume_fills_missing_or_wrong_shape_views(tmp_path, monkeypatch):
    cfg = pagas.PAGaS.default_config()
    scene, output = tmp_path / "scene", tmp_path / "run"
    names = _empty_sfm_scene(scene)
    cfg.data.source, cfg.train.output = str(scene), str(output)
    cfg.train.device, cfg.train.steps = "cpu", 2
    cfg.data.depth_folder, cfg.data.scale_factors = "depth", [2, 1]
    cfg.validate()
    from splatforge.studio.methods import pixel_refinement as pixel

    refiner = pixel.refine_view
    calls = []

    def interrupted(target, *args, **kwargs):
        calls.append(target[0].name)
        if len(calls) == 2:
            raise InterruptedError("between views")
        return refiner(target, *args, **kwargs)

    monkeypatch.setattr(pixel, "refine_view", interrupted)
    with pytest.raises(InterruptedError):
        pagas.PAGaS.train_run(cfg)
    folder = output / "refinement" / "depth"
    with np.load(folder / "000000.npz") as archive:
        first = archive[archive.files[0]]
        assert archive.files[0] == "arr_0" and first.shape == (8, 8)
        assert tuple(archive["image_size"]) == first.shape
    assert np.all(first[0] == 0) and np.all(first[1:] > 0)
    calls.clear()

    def record(target, *args, **kwargs):
        calls.append(target[0].name)
        return refiner(target, *args, **kwargs)

    monkeypatch.setattr(pixel, "refine_view", record)
    np.savez(folder / "000001.npz", np.ones((1, 1)))
    pagas.PAGaS.train_run(cfg, resume="latest")
    assert calls == names[1:]
    assert pagas.PAGaS.export_run(cfg, output)["views"] == 3
    assert np.load(folder / "000001.npz")["arr_0"].shape == (8, 8)
    np.testing.assert_allclose(np.load(folder / "000000.npz")["arr_0"], first)
    # An internally consistent depth header can still describe the wrong camera.
    np.savez(folder / "000001.npz", np.ones((4, 16)), image_size=(4, 16))
    with pytest.raises(ValueError, match="v1.png"):
        pagas.PAGaS.export_run(cfg, output)
    calls.clear()
    pagas.PAGaS.train_run(cfg, resume="latest")
    assert calls == [names[1]]
    assert pagas.PAGaS.export_run(cfg, output)["views"] == 3
    cfg.data.source = str(tmp_path / "archived-input")
    assert pagas.PAGaS.export_run(cfg, output)["views"] == 3
    cfg.data.source = str(scene)
    (scene / "views.cfg").write_text("v2.png\nv1.png\nv1.png\nv0.png\nv0.png\nv1.png\n")
    with pytest.raises(ValueError, match="order"):
        pagas.PAGaS.train_run(cfg, resume="latest")


@pytest.mark.parametrize("tilt,size", [(0., 2), (0.75, 2), (0.75, 9)])
def test_softgs_chart_frames_on_oriented_planes(tilt, size):
    y, x = np.mgrid[:size, :size] / (size - 1.)
    vertices = np.stack((x, y, tilt*y), axis=-1).reshape(-1, 3)
    ids = np.arange(size*size).reshape(size, size)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]
    faces = np.concatenate((np.stack((a, b, c), -1), np.stack((c, b, d), -1))).reshape(-1, 3)
    chart = Atlas(vertices, faces)
    normal = np.array([0., -tilt, 1.]) / np.hypot(1., tilt)
    expected = np.column_stack(([0., normal[2], -normal[1]], [-1., 0., 0.], normal))
    np.testing.assert_allclose(chart.frames, np.broadcast_to(expected, chart.frames.shape), atol=1e-13)
    np.testing.assert_allclose(chart.height, 0., atol=1e-13)


def test_softgs_export_and_resume_reject_malformed_operator(source, tmp_path):
    import shutil
    from splatforge.studio.config import load_config

    _, _, _, valid = source
    cfg = load_config(valid.parent / "config.yaml")
    cfg.train.output = str(tmp_path)
    cfg.save(tmp_path / "config.yaml")
    operator = tmp_path / "operator.npz"
    shutil.copyfile(valid, operator)
    assert softgs.SoftGS.export_run(cfg, tmp_path)["path"] == str(operator)
    with np.load(valid, allow_pickle=False) as data:
        tables = dict(data)
    tables["gradient"] = tables["gradient"][:, :-1]
    np.savez(operator, **tables)
    for bad_archive in (False, True):
        if bad_archive:
            operator.write_bytes(b"truncated operator")
        with pytest.raises(ValueError, match="Invalid SoftGS operator"):
            softgs.SoftGS.train_run(cfg, resume="latest")
        with pytest.raises(ValueError, match="Invalid SoftGS operator"):
            softgs.SoftGS.export_run(cfg, tmp_path)


def _ply(path, points, log_scale=(-3.5, -4.0, -4.5), degree=3):
    names = [
        *"xyz",
        "opacity",
        *[f"scale_{i}" for i in range(3)],
        *[f"rot_{i}" for i in range(4)],
        *[f"f_dc_{i}" for i in range(3)],
        *[f"f_rest_{i}" for i in range(3 * ((degree + 1) ** 2 - 1))],
    ]
    rng = np.random.default_rng(523)
    rows = np.zeros(len(points), dtype=[(n, "f4") for n in names])
    for i, c in enumerate("xyz"):
        rows[c] = points[:, i]
    rows["opacity"], rows["rot_0"] = 3.0, 1.0
    for i, v in enumerate(log_scale):
        rows[f"scale_{i}"] = v
    for n in names:
        if n.startswith("f_"):
            rows[n] = rng.normal(0, 0.11, len(rows))
    PlyData([PlyElement.describe(rows, "vertex")]).write(path)


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    root = tmp_path_factory.mktemp("source")
    pts = np.array(
        [
            [-0.21, -0.19, -0.06],
            [0.22, -0.18, 0.02],
            [-0.2, 0.18, 0.04],
            [0.21, 0.18, -0.02],
            [0.01, -0.02, 0.07],
            [0.06, 0.1, 0.025],
            [0.1, -0.08, 0.02],
            [-0.11, 0.02, 0.015],
            [-0.2, -0.02, 0.03],
        ]
    )
    controls = pts[:5]
    _ply(root / "model.ply", pts)
    np.save(root / "controls.npy", controls)
    write_mesh(root / "mesh.ply", pts, ConvexHull(pts).simplices)
    cfg = softgs.SoftGS.default_config()
    cfg.data.source, cfg.data.source_controls, cfg.data.surface = (
        str(root / name) for name in ("model.ply", "controls.npy", "mesh.ply")
    )
    cfg.data.grid_cells = (2, 2, 2)
    cfg.train.output = str(root / "run")
    path = softgs.SoftGS.train_run(cfg)
    assert softgs.SoftGS.train_run(cfg, resume="latest") == path
    return root, pts, controls, path


@pytest.mark.parametrize("kind", ["rigid", "shear", "local", "fold", "wrong_count"])
def test_softgs_native_operator_transport(source, tmp_path, kind):
    root, points, controls, op = source
    A = Rotation.from_rotvec([0.3, -0.1, 0.2]).as_matrix()
    if kind == "shear":
        A = np.array([[1, 0.1, -0.04], [0.06, 0.93, 0.1], [0, 0, 1.13]])
    if kind == "fold":
        A = np.diag([-1.0, 1.0, 1.0])
    offset = np.array([0.12, -0.3, 0.01])
    target = controls @ A.T + offset
    if kind == "wrong_count":
        target = target[1:]
    if kind == "local":
        target = controls.copy()
        target[-1] += [0.004, -0.007, 0.008]
    np.save(tmp_path / "target.npy", target)
    edited = tmp_path / "edit.ply"
    args = (root / "model.ply", op, tmp_path / "target.npy", edited)
    if kind in ("fold", "wrong_count"):
        with pytest.raises(ValueError, match="folds|count"):
            edit(*args)
        assert not edited.exists()
        return
    edit(*args)
    inp, _, logs, frame = _model(root / "model.ply")
    out, moved, new_logs, new_frame = _model(edited)
    np.testing.assert_allclose(moved[: len(target)], target, atol=2e-7)
    if kind == "local":
        assert (
            0.00001 < np.linalg.norm(moved[len(target) :] - points[len(target) :]) < 0.1
        )
        return
    np.testing.assert_allclose(moved, points @ A.T + offset, atol=1e-7)
    old_cov = (frame * np.exp(2 * logs[:, None])) @ frame.transpose(0, 2, 1)
    new_cov = (new_frame * np.exp(2 * new_logs[:, None])) @ new_frame.transpose(0, 2, 1)
    np.testing.assert_allclose(new_cov, A @ old_cov @ A.T, rtol=3e-6, atol=1e-9)
    if kind == "rigid":
        dirs = np.random.default_rng(720).normal(size=(41, 3))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

        def coeff(ply):
            rows = ply["vertex"].data
            a = np.stack([rows[f"f_rest_{i}"] for i in range(45)], axis=1).reshape(
                -1, 3, 15
            )
            return a

        expected = coeff(inp) @ _sh_basis(dirs @ A, 3)[:, 1:].T
        np.testing.assert_allclose(
            coeff(out) @ _sh_basis(dirs, 3)[:, 1:].T, expected, rtol=1e-5, atol=2e-8
        )


def test_external_softgs_measure_uses_full_box_width(tmp_path):
    file = tmp_path / "measure.npz"
    np.savez(
        file,
        lower=[-1.0, 1.0, 3.0],
        width=[2.0, 2.0, 2.0],
        spans=2,
        source_cell_measure_density=np.arange(1, 9),
    )
    points = np.zeros((2, 3))
    x, volume, weighted = _sites(
        SimpleNamespace(measure=str(file)), points, points, points[:, 0], points
    )
    assert np.all(x.min(0) > [-1, 1, 3]) and np.all(x.max(0) < [1, 3, 5])
    np.testing.assert_allclose(volume.sum(), 8.0)
    np.testing.assert_allclose(weighted.sum(), 36.0)


def test_softgs_extreme_thin_covariance(source, tmp_path):
    root, p, c, op = source
    # The three log-radii remain representable even though the covariance
    # determinant underflows in linear space.
    _ply(tmp_path / "thin.ply", p, (-3.5, -40.0, -800.0), degree=0)
    A = np.array([[1.0, 0.12, 0.03], [0.07, 0.95, 0.0], [0.02, -0.1, 1.2]])
    np.save(tmp_path / "target.npy", c @ A.T)
    cfg = softgs.SoftGS.default_config()
    cfg.data.source = str(tmp_path / "thin.ply")
    cfg.data.source_controls = str(root / "controls.npy")
    cfg.data.surface = str(root / "mesh.ply")
    cfg.data.grid_cells = (2, 2, 2)
    build(cfg, tmp_path / "thin.npz")
    edit(
        cfg.data.source,
        tmp_path / "thin.npz",
        tmp_path / "target.npy",
        tmp_path / "out.ply",
    )
    _, _, logs, frame = _model(tmp_path / "out.ply")
    assert np.isfinite(logs).all()
    np.testing.assert_allclose(
        logs.sum(-1), -843.5 + np.log(np.linalg.det(A)), atol=1e-4
    )
    np.testing.assert_allclose(np.linalg.det(frame), 1.0, atol=2e-6)


def test_softgs_source_camera_tsdf(tmp_path):
    pytest.importorskip("open3d")
    from splatforge.studio.methods.source_fusion import fuse

    xx, yy = np.meshgrid(np.linspace(-0.55, 0.55, 13), np.linspace(-0.55, 0.55, 13))
    pts = np.stack((xx, yy, np.full_like(xx, 2.0)), axis=-1).reshape(-1, 3)
    _ply(tmp_path / "plane.ply", pts, np.log([0.07, 0.07, 0.01]), degree=0)
    cam = tmp_path / "transforms.json"
    poses = [np.diag([1.0, -1.0, -1.0, 1.0]) for _ in range(3)]
    for dx, pose in zip((-0.1, 0, 0.12), poses):
        pose[0, 3] = dx
    cam.write_text(
        json.dumps(
            {
                "w": 64,
                "h": 64,
                "camera_angle_x": 0.85,
                "frames": [{"transform_matrix": p.tolist()} for p in poses],
            }
        )
    )
    v, f = fuse(str(cam), _model(tmp_path / "plane.ply"), "cpu")
    assert len(f) > 20 and np.isfinite(v).all()
    np.testing.assert_allclose(np.median(v[:, 2]), 2.0, atol=0.02)
    controls = np.array(
        [[-0.2, -0.2, 2.0], [0.2, -0.2, 2.0], [-0.2, 0.2, 2.0], [0.2, 0.2, 2.01]]
    )
    np.save(tmp_path / "control.npy", controls)
    cfg = softgs.SoftGS.default_config()
    cfg.data.source = str(tmp_path / "plane.ply")
    cfg.data.source_controls = str(tmp_path / "control.npy")
    cfg.data.cameras = str(cam)
    cfg.data.grid_cells = (2, 2, 2)
    build(cfg, tmp_path / "camera-operator.npz")
    np.save(tmp_path / "target.npy", controls + np.array([0.02, 0, 0]))
    edit(
        cfg.data.source,
        tmp_path / "camera-operator.npz",
        tmp_path / "target.npy",
        tmp_path / "moved.ply",
    )
    np.testing.assert_allclose(
        _model(tmp_path / "moved.ply")[1], pts + [0.02, 0, 0], atol=1e-6
    )


@pytest.mark.parametrize("angle", [0.0, 0.21])
def test_pagas_projected_ellipse_vjp_and_occluded_layer(angle):
    from splatforge.studio.methods.pixel_refinement import splat_pixels

    camera = _camera().to("cpu", torch.float64)
    c, s = np.cos(angle), np.sin(angle)
    camera.world_to_camera[:3, :3] = torch.tensor(
        [[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=torch.float64
    )
    xyz = torch.tensor(
        [[0.04, -0.023, 1.6], [0.08, -0.046, 3.2]],
        dtype=torch.float64,
        requires_grad=True,
    )
    sig = torch.tensor([0.11, 0.22], dtype=torch.float64, requires_grad=True)
    colors = torch.tensor([[1.0, 0.2, 0], [0, 0.3, 1]], dtype=torch.float64)

    def render(x, scale):
        rgb, depth, alpha = splat_pixels(
            x,
            colors,
            camera,
            camera.K,
            (8, 8),
            1.42,
            world_sigma=scale,
            depth_band=0.01,
        )
        return torch.cat(
            (
                (rgb * alpha[..., None]).flatten(),
                (depth[..., 0] * alpha).flatten(),
                alpha.flatten(),
            )
        )

    assert torch.autograd.gradcheck(
        render, (xyz, sig), fast_mode=True, eps=1e-6, atol=3e-6
    )
    gradient, grad_sigma = torch.autograd.grad(render(xyz, sig).sum(), (xyz, sig))
    assert gradient[0].norm() > 0 and grad_sigma[0].abs() > 0
    assert not gradient[1].any() and grad_sigma[1] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Gram comparison")
def test_softgs_cuda_gram_and_cpu_edit_agree(source, tmp_path):
    root, pts, controls, cpu = source
    cfg = softgs.SoftGS.default_config()
    cfg.data.source = str(root / "model.ply")
    cfg.data.surface = str(root / "mesh.ply")
    cfg.data.source_controls = str(root / "controls.npy")
    cfg.data.grid_cells = (2, 2, 2)
    cfg.train.device = "cuda"
    build(cfg, tmp_path / "cuda.npz")
    target = controls.copy()
    target[-1] += [0.004, -0.007, 0.008]
    np.save(tmp_path / "target.npy", target)
    for name, op in (("cpu", cpu), ("cuda", tmp_path / "cuda.npz")):
        edit(cfg.data.source, op, tmp_path / "target.npy", tmp_path / f"{name}.ply")
    _, a, sa, qa = _model(tmp_path / "cpu.ply")
    _, b, sb, qb = _model(tmp_path / "cuda.ply")
    np.testing.assert_allclose(a, b, atol=3e-6)
    np.testing.assert_allclose(
        (qa * np.exp(2 * sa[:, None])) @ qa.transpose(0, 2, 1),
        (qb * np.exp(2 * sb[:, None])) @ qb.transpose(0, 2, 1),
        atol=3e-7,
    )


def test_softgs_studio_cuda_build_and_edit(studio_cuda_launches, source, tmp_path):
    root, _, controls, operator = source
    native = tmp_path / "native"
    main([
        "train", "softgs", "--config", str(operator.parent / "config.yaml"),
        "--output", str(native), "--device", "cuda", "--set", "render.native_cuda=true",
    ])
    main(["train", "--output", str(native), "--resume", "latest"])
    with np.load(operator) as expected, np.load(native / "operator.npz") as actual:
        for key in ("influence", "gradient", "support"):
            np.testing.assert_allclose(actual[key], expected[key], atol=2e-6, rtol=2e-6)

    target_path = tmp_path / "target.npy"
    target = controls.copy()
    target[-1] += [0.004, -0.007, 0.008]
    np.save(target_path, target)

    rows = []
    for device, run in (("cpu", operator.parent), ("cuda", native)):
        output = tmp_path / f"{device}.ply"
        main([
            "export", "--run", str(run), "--kind", "edit", "--device", device,
            "--set", f"export.target_controls={json.dumps(str(target_path))}",
            "--set", f"export.output={json.dumps(str(output))}",
        ])
        rows.append(PlyData.read(output)["vertex"].data)
    for field in rows[0].dtype.names:
        np.testing.assert_allclose(rows[0][field], rows[1][field], atol=1e-6, rtol=1e-6)

    mesh = read_mesh(root / "mesh.ply")
    charts = Atlas(mesh.vertices, mesh.faces, device="cuda")
    with pytest.raises(ValueError, match="do not cover"):
        charts.basis(np.array([[100.0, 100.0, 100.0]]))
    np.save(target_path, controls * [-1.0, 1.0, 1.0])
    folded = tmp_path / "folded.ply"
    with pytest.raises(ValueError, match="folds"):
        edit(root / "model.ply", native / "operator.npz", target_path, folded, device="cuda")
    assert not folded.exists()
    assert {"chart_basis", "apply_controls"} <= studio_cuda_launches


def test_softgs_rejects_changed_source_support(source, tmp_path):
    root, pts, controls, op = source
    _ply(tmp_path / "other.ply", pts, (-2.0, -3.0, -4.0))
    with pytest.raises(ValueError, match="log_scales changed"):
        edit(tmp_path / "other.ply", op, root / "controls.npy", tmp_path / "out.ply")
