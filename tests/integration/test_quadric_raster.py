"""QGS cached cameras and fused rasterization checks."""

from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from splatforge.studio.cameras import Camera
from splatforge.studio.data import DataManager
from splatforge.studio.methods import methods


def test_cached_quadric_rgba_is_scaled_once(tmp_path):
    cfg = methods.get("qgs").default_config()
    cfg.data.source = str(tmp_path)
    cfg.data.qgs_rgba_cache = True
    cfg.validate()
    mgr = DataManager.__new__(DataManager)
    mgr.config = cfg.data
    mgr.background = 0.
    path = tmp_path / "rgba.png"
    Image.new("RGBA", (5, 4), color=(255, 0, 10, 128)).save(path)
    cam = Camera(torch.tensor([[30., 0., 4.9], [0., 29., 4.], [0., 0., 1.]]), torch.eye(4), 10, 8)
    frame = SimpleNamespace(camera=cam, image=path, mask=None, prior=None)
    mgr.frames = [frame]
    item = mgr._load(0)
    assert item["raw_image"].shape == (4, 5, 3) and item["raw_image"][0, 0, 0] == 1
    assert item["camera"].K[0, 2] == pytest.approx(2.45)
    torch.testing.assert_close(item["image"][..., 0], item["mask"][..., 0])
    frame.mask = path
    with pytest.raises(ValueError, match="separate mask"):
        mgr._load(0)
    frame.mask = None
    cfg.data.qgs_rgba_cache = False
    with pytest.raises(ValueError, match="resolution mismatch"):
        mgr._load(0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires native QGS")
def test_fused_quadric_queue_maps_and_gradients():
    from splatforge.studio.methods.surface_rays import SurfaceRayRenderer
    from splatforge.studio.renderers import GaussianView

    cfg = methods.get("qgs").default_config().render
    cfg.native_cuda = True
    cfg.background = (.14, .2, .33)
    cfg.depth_ratio = .2
    cam = Camera(torch.tensor([[30., 0., 9.], [0., 28., 8.7], [0., 0., 1.]], device="cuda"),
                 torch.eye(4, device="cuda"), 19, 17)
    t = torch.arange(13, device="cuda") / 12.
    fields = [
        torch.stack((.11*t.cos(), .1*(8*t).sin(), 1.6 + t), 1),
        torch.stack((1+t*.01, -.08+t*.2, .12-t*.1, .12*t), 1),
        torch.stack((.22+t*.02, torch.where(t<.3,-.35,.25), .03+t*.01), 1),
        .26+.2*t, torch.stack((.14+.4*t, .08*t, .1+.5*t), 1),
    ]
    for a in fields:
        a.requires_grad_()
    scene = GaussianView(fields[0], fields[1], fields[2].abs(), fields[3], fields[4][:, None], 0)
    scene.signed_scales = fields[2]

    def run(fused):
        cfg.fused_rasterizer = fused
        out = SurfaceRayRenderer(cfg, mode="qgs").render(scene, cam)
        maps = torch.cat((out.rgb, out.alpha, out.normal_numerator, out.median_depth, out.depth,
                          out.distortion_l2 * 10000), -1)
        probe = torch.linspace(-.6, .9, maps.numel(), device="cuda").view_as(maps)
        grads = torch.autograd.grad((maps * probe).mean(), [*fields, out.projected_means])
        return maps, grads

    ref, dr = run(False)
    got, dg = run(True)
    torch.testing.assert_close(got, ref, atol=1.e-4, rtol=5.e-4)
    for a, b in zip(dg, dr):
        assert torch.isfinite(a).all() and a.abs().max() > 0
        torch.testing.assert_close(a, b, atol=1.e-4, rtol=2.e-3)


def test_quadric_normal_uses_observed_alpha_and_scalar_reduction():
    cfg = methods.get("qgs").default_config()
    cfg.author_recipe = True
    cfg.loss.normal = .03
    cfg.loss.depth_distortion = 10000.
    method = methods.get("qgs")(cfg)
    cam = Camera(torch.tensor([[5., 0., 2.], [0., 5., 2.], [0., 0., 1.]]), torch.eye(4), 4, 4)
    depth = torch.ones(4, 4, 1)
    normal = torch.zeros(4, 4, 3)
    normal[..., 2] = -1.
    out = SimpleNamespace(depth=depth, alpha=depth*0, normal_numerator=normal,
                          distortion_l2=depth*.0001, surface_curvature=depth*0)
    sample = {"camera": cam, "mask": depth}
    a = method.regularization(None, sample, out, 7000)["surface_normal"]
    sample["mask"] = depth * 0
    b = method.regularization(None, sample, out, 7000)["surface_normal"]
    assert a.ndim == b.ndim == 0 and 0 < a < b


def test_qgs_voxel_grid_camera_contract(tmp_path):
    from splatforge.studio.exporters import TSDFExporter

    cfg = methods.get("qgs").default_config().export
    cfg.tsdf_backend = "open3d-surface-vbg"
    with pytest.raises(ValueError, match="QGS"):
        TSDFExporter().export(SimpleNamespace(method=SimpleNamespace(name="2dgs")), tmp_path, cfg)


def test_qgs_voxel_grid_plane(tmp_path):
    pytest.importorskip("open3d")
    from splatforge.studio.exporters import TSDFExporter
    from plyfile import PlyData

    cfg = methods.get("qgs").default_config().export
    cfg.tsdf_backend = "open3d-surface-vbg"
    cfg.voxel_size, cfg.truncation = .032, .128
    cam = Camera(torch.tensor([[51., 0., 31.], [0., 51., 22.], [0., 0., 1.]]), torch.eye(4), 64, 48)
    depth = torch.full((48, 64, 1), 1.1)
    mask = torch.ones_like(depth)
    mask[:, 32:] = .4
    data = SimpleNamespace(train_indices=[0], frames=[SimpleNamespace(camera=cam)],
                           sample=lambda *_: {"mask": mask, "camera": cam})
    render = SimpleNamespace(rgb=mask.expand(-1, -1, 3), depth=depth, alpha=mask)
    p = SimpleNamespace(method=SimpleNamespace(name="qgs"), data=data,
                        model=SimpleNamespace(device="cpu"), render=lambda _: render)
    path = tmp_path / "surface.ply"
    rep = TSDFExporter().export(p, path, cfg)
    assert rep["block_resolution"] == 8 and rep["weight_threshold"] == 0 and rep["faces"] > 50
    pts = PlyData.read(path)["vertex"].data
    assert abs(pts["z"].mean()-1.1) < .02 and pts["x"].max() < .06
