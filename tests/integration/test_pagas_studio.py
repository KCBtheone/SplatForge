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


def test_dtu_fusion_uses_named_depth_and_training_mask(tmp_path):
    from types import SimpleNamespace
    from PIL import Image
    from splatforge.studio.methods.pixel_refinement import _fusion_depth

    depth = np.ones((46, 48), np.float32)
    depth[14, 14] = 3.
    np.savez(tmp_path / "depth.npz", image_size=depth.shape, arr_0=depth)
    mask = np.full(depth.shape, 255, np.uint8)
    mask[23, 24] = 0
    Image.fromarray(mask).save(tmp_path / "mask.png")
    frame = SimpleNamespace(camera=SimpleNamespace(width=48, height=46), mask=tmp_path / "mask.png")
    z = _fusion_depth(tmp_path / "depth.npz", frame)
    assert z.shape == depth.shape and not z[21:26, 22:27].any()
    assert z[23, 21] == z[20, 24] == 1 and z[14, 14] == 0
    assert not z[:10].any() and not z[:, -10:].any() and z[10, 10] == 1


def test_dtu_fusion_requires_native_complete_plan():
    cfg = pagas.PAGaS.default_config()
    cfg.data.source = "scan24"
    cfg.export.kind = "mesh"
    with pytest.raises(ValueError, match="all-view native"):
        cfg.validate()
    cfg.data.pagas_dtu = True
    cfg.data.scale_factors = [2, 1]
    cfg.data.target_view = 0
    with pytest.raises(ValueError, match="all-view native"):
        cfg.validate()
    cfg.data.target_view = None
    cfg.validate()


def test_dtu_mesh_export_matches_saved_view_order(tmp_path, capsys):
    o3d = pytest.importorskip("open3d")
    from PIL import Image

    scene, _, run = _run_directory(tmp_path)
    model = scene / "sparse" / "0"
    model.mkdir(parents=True)
    (model / "cameras.txt").write_text("1 PINHOLE 64 64 500 500 32 32\n")
    (model / "images.txt").write_text("1 1 0 0 0 0 0 0 1 a.png\n\n2 1 0 0 0 -1 0 0 1 b.png\n\n")
    (model / "points3D.txt").touch()
    for name in ("a.png", "b.png"):
        Image.new("RGB", (64, 64), "white").save(scene / "images" / name)
    result = run / "refinement"
    (result / "depth").mkdir(parents=True)
    (result / "views.cfg").write_text("b.png\na.png\na.png\nb.png\n")
    for i, value in enumerate((1., .4)):
        np.savez(result / "depth" / f"{i:06d}.npz", arr_0=np.full((64, 64), value, np.float32))
    config = pagas.PAGaS.default_config()
    config.data.source = str(scene)
    config.data.pagas_dtu = True
    config.data.scale_factors = [2, 1]
    config.save(run / "config.yaml")
    main(["export", "--run", str(run), "--kind", "mesh"])
    report = json.loads(capsys.readouterr().out)
    assert report["views"] == 2 and report["faces"] > 50
    surface = o3d.io.read_triangle_mesh(report["path"])
    # The larger plane is the first depth map, attached to camera b at x=1.
    center = np.asarray(surface.vertices).mean(0)
    assert abs(center[0] - 1) < .02 and abs(center[2] - 1) < .002


def test_dtu_depth_pyramid_and_mask():
    from splatforge.studio.cameras import Camera
    from splatforge.studio.methods.pixel_refinement import _lift_depth, _pyramid_view

    cam = Camera(torch.eye(3), torch.eye(4), 8, 8)
    z = torch.full((8, 8), 2.)
    z[0, 0] = 0
    z[1, 0] = 5
    _, k, _, small, mask = _pyramid_view((cam, torch.ones(8,8,3), z, z>0), 2)
    assert k[0,0] == .5 and small[0,0] == 3 and mask[2,2]
    up = _lift_depth(torch.tensor([[1., 3.], [5., 0.]]))
    assert up.shape == (4,4) and up[1,1] == 1 and up[1,2] == 2
    assert up[2,2] == 3 and up[3,3] == 0


def _dtu_pair(device):
    from splatforge.studio.cameras import Camera

    h, w = 28, 36
    k = torch.tensor([[29., 0., 18.], [0., 30., 14.], [0., 0., 1.]],device=device)
    y,x = torch.meshgrid(torch.arange(h,device=device),torch.arange(w,device=device),indexing="ij")
    d = 1.5 + .0012*x + .00003*y + .1*(x>18)
    rgb = torch.stack((x/w, y/h, .5+.5*torch.sin(.86*x+.7*y)), -1)
    views = []
    for dx in (0.,.081):
        pose = torch.eye(4,device=device)
        pose[0,3],pose[2,3] = dx,.15*dx
        views.append((Camera(k, pose, w,h),rgb,d,d>0))
    return views


def test_dtu_refines_depth_and_retains_invalid_pixels():
    from splatforge.studio.methods.pixel_refinement import _refine_dtu, _lift_depth, _pyramid_view

    views = _dtu_pair("cpu")
    views[0][2][:2] = 0.
    views[0][3][:2] = False
    views[0][2][0, 7] = 1.5
    views[0][3][0, 7] = True
    out = _refine_dtu(views,3,2.,False)
    _, _, _, coarse, active = _pyramid_view(views[0],2)
    initial = _lift_depth(coarse*active)
    assert initial[0,7] == 0 and out[0,7] == 0
    assert out[:2].count_nonzero() == 0 and out.isfinite().all()
    assert (out[2:]-initial[2:]).abs().mean() > 1e-6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="PAGaS depth adjoint")
def test_dtu_pagas_color_coverage_and_depth_derivative():
    from splatforge.studio.methods.pixel_refinement import (
        _dtu_transforms, _dtu_photo, _photo_loss, _refine_dtu, splat_pixels, pixel_rays)
    from splatforge.studio.native_kernels import depth_blend

    views = _dtu_pair("cuda")
    cam, rgb, depth, mask = views[0]
    h,w = depth.shape
    k = cam.K
    rays = pixel_rays(k, width=w, height=h)[mask]
    obs = [(c,c.K,image,m.float()) for c,image,z,m in views]
    relative, transforms = _dtu_transforms(cam,rays,k,obs)
    z = depth[mask].requires_grad_()
    color = rgb[mask]
    rgba = depth_blend(z,relative,transforms,color,(h,w),.05)
    targets = torch.stack([i[1] for i in views])
    weights = torch.ones(2,h,w,device=z.device)
    loss = _dtu_photo(rgba,targets,weights)
    grad, = torch.autograd.grad(loss,z)
    sigma = z/(2*rays.norm(dim=1)*(k[0,0]*k[1,1]).sqrt())
    torch_loss = 0.
    with torch.backends.cudnn.flags(allow_tf32=False):
        for i,(ctx,k2,truth,weight) in enumerate(obs):
            p,_,a = splat_pixels(rays*z[:,None],color,ctx,k2,(h,w),1.42,world_sigma=sigma,depth_band=.05)
            torch.testing.assert_close(rgba[i,:,:,:3],p*a[...,None],atol=3e-5,rtol=1e-4)
            torch.testing.assert_close(rgba[i,:,:,3],a,atol=3e-5,rtol=1e-4)
            torch_loss += _photo_loss(p*a[...,None],truth,a,weight)/2
        expected, = torch.autograd.grad(torch_loss,z)
    assert (loss-torch_loss).abs() < 1.e-4
    assert grad.norm() > 0 and (grad-expected).norm() < .005*expected.norm()
    depth[:2] = 0.
    mask[:2] = False
    depth[0,7], mask[0,7] = 1.5, True
    test = _refine_dtu(views,3,2.,True)
    assert test.isfinite().all() and test.min()>=0 and test[0,7] == 0 and test[10,10] > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="dense depth compositing")
def test_dtu_pagas_keeps_all_visible_hits_in_dense_bins():
    from splatforge.studio.native_kernels import depth_blend

    # More than two local batches fall inside the same front layer.
    n = 21
    z = torch.linspace(1., 1.02, n, device="cuda")
    z[0] = 1.3
    z.requires_grad_()
    rays = torch.tensor([0., 0., 1., .022], device=z.device).expand(1, n, 4).contiguous()
    camera = torch.tensor([[8., 8., 1.5, 1.5, 0., 0., .12]], device=z.device)
    color = torch.linspace(.1, .9, n, device=z.device)[:, None].repeat(1, 3)
    hit = depth_blend(z, rays, camera, color, (3, 3), .05)[0,1,1]
    r2 = (.022*8*z[1:]/(z[1:]+.12)).square()
    alpha = r2/(r2+.3)
    t = torch.cat((torch.ones_like(z[:1]),(1-alpha).cumprod(dim=0)))
    expected = torch.cat(((color[1:]*(t[:-1]*alpha)[:, None]).sum(0),1.-t[-1:]))
    torch.testing.assert_close(hit,expected)
    g, = torch.autograd.grad(hit.sum(),z)
    ref, = torch.autograd.grad(expected.sum(),z)
    assert g[0]==0 and g[-1].abs()>0
    torch.testing.assert_close(g,ref,atol=2.e-6,rtol=1.e-4)
