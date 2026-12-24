"""Regression checks for the SOF DTU RGB targets and ordered intersections."""

from types import SimpleNamespace

import pytest
from PIL import Image
import torch

from splatforge.studio.cameras import Camera
from splatforge.studio.data import DataManager
from splatforge.studio.methods import methods


def test_sof_target_keeps_unmasked_rgb(tmp_path):
    cfg = methods.get("sof").default_config()
    cfg.data.source = str(tmp_path)
    cfg.data.sof_raw_rgba = True
    cfg.data.downscale = 2
    cfg.validate()
    manager = DataManager.__new__(DataManager)
    path = tmp_path / "sample.png"
    Image.new("RGBA", (10, 8), (60, 70, 84, 0)).save(path)
    manager.config = cfg.data
    manager.frames = [SimpleNamespace(camera=Camera(torch.eye(3), torch.eye(4), 10, 8),
                                      image=path, mask=None, prior=None)]
    item = manager._load(0)
    assert item["image"].shape == (4, 5, 3) and not item["mask"].any()
    torch.testing.assert_close(item["image"][0, 0], torch.tensor([60., 70., 84.]) / 255)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires SOF CUDA")
def test_solid_hierarchy_maps_and_adjoint():
    from splatforge.studio.methods.surface_rays import SurfaceRayRenderer
    from splatforge.studio.renderers import GaussianView

    cfg = methods.get("sof").default_config().render
    cfg.native_cuda = True
    cam = Camera(torch.tensor([[30., 0., 10.], [0., 28., 8.7], [0., 0., 1.]], device="cuda"),
                 torch.eye(4, device="cuda"), 20, 17)
    t = torch.arange(73, device="cuda") / 72.
    fields = [
        torch.stack((.26*(31*t).cos(), .17*(38*t).sin(), 1.6 + .3*(17*t).cos()+t*.23), 1),
        torch.stack((1+t*.01, -.08+t*.2, .12-t*.1, .12*t), 1),
        torch.stack((.16+t*.02, .23-t*.09, .18+t*.045), 1),
        .1+.09*t, torch.stack((.14+.4*t, .08*t, .1+.5*t), 1),
    ]
    for a in fields:
        a.requires_grad_()
    scene = GaussianView(*fields[:4], fields[4][:, None], 0)

    def run(fused):
        cfg.fused_rasterizer = fused
        out = SurfaceRayRenderer(cfg, mode="sof").render(scene, cam)
        maps = torch.cat((out.rgb, out.alpha, out.normal_numerator, out.depth,
                          out.distortion_l2 * 1000), -1)
        probe = torch.linspace(-.6, .9, maps.numel(), device="cuda").view_as(maps)
        grads = torch.autograd.grad((maps * probe).mean(), fields)
        if fused:
            votes = out.projected_means.gof_statistics
            assert votes[:, 2].max() > 0 and torch.isfinite(votes).all()
        return maps, grads

    ref, dr = run(False)
    got, dg = run(True)
    torch.testing.assert_close(got, ref, atol=2.e-4, rtol=5.e-4)
    for a, b in zip(dg, dr):
        assert torch.isfinite(a).all() and a.abs().max() > 0
        torch.testing.assert_close(a, b, atol=1.e-4, rtol=3.e-3)


def test_sof_fusion_refreshes_filter_and_intersects_masks(tmp_path):
    pytest.importorskip("open3d")
    from plyfile import PlyData
    from splatforge.studio.exporters import TSDFExporter

    cfg = methods.get("sof").default_config()
    opt = cfg.export
    opt.kind, opt.tsdf_backend = "tsdf", "open3d-surface-vbg"
    opt.depth_max, opt.voxel_size, opt.truncation = 6., .025, .2
    opt.mask_background, opt.alpha_min = True, .5
    K = torch.tensor([[60., 0., 32.], [0., 60., 24.], [0., 0., 1.]])
    cam = Camera(K, torch.eye(4), 64, 48)
    depth = torch.full((48, 64, 1), 1.2)
    mask, alpha = torch.ones_like(depth), torch.ones_like(depth)
    mask[:, :16] = .4
    alpha[:, 48:] = .4
    calls = []
    data = SimpleNamespace(train_indices=list(range(4)), frames=[SimpleNamespace(camera=cam)] * 4,
                           sample=lambda *_: {"mask": mask, "camera": cam})

    def render(camera):
        calls.append("render")
        return SimpleNamespace(rgb=depth.expand(-1, -1, 3), depth=depth, alpha=alpha)

    p = SimpleNamespace(method=SimpleNamespace(name="sof"), config=cfg, data=data,
                        model=SimpleNamespace(device="cpu"), render=render,
                        refresh_filter=lambda: calls.append("refresh"))
    path = tmp_path / "plane.ply"
    rep = TSDFExporter().export(p, path, opt)
    assert calls == ["refresh"] + ["render"] * 4
    assert rep["block_resolution"] == 16 and rep["weight_threshold"] == 3 and rep["faces"] > 100
    points = PlyData.read(path)["vertex"].data
    assert abs(points["z"].mean() - 1.2) < .02
    assert points["x"].min() > -.35 and points["x"].max() < .35
