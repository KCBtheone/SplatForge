"""Tangent disks on a partial tile, including oblique and sub-pixel disks."""

import pytest
import torch

from splatforge.studio.cameras import Camera
from splatforge.studio.methods import methods
from splatforge.studio.methods.surface_rays import SurfaceRayRenderer
from splatforge.studio.renderers import GaussianView


def test_disk_fused_requires_native_cuda():
    cfg = methods.get("2dgs").default_config()
    cfg.data.source = "scan24"
    cfg.render.fused_rasterizer = True
    with pytest.raises(ValueError, match="fused_rasterizer"):
        cfg.validate()
    cfg.render.native_cuda = True
    cfg.validate()
    cfg.render.behavior = "preview"
    with pytest.raises(ValueError, match="fused_rasterizer"):
        cfg.validate()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="uses CUDA disk rasterizer")
def test_disk_pixel_maps_and_adjoints():
    k = torch.tensor([[26., 0., 10.5], [0., 24., 8.5], [0., 0., 1.]], device="cuda")
    cam = Camera(k, torch.eye(4, device="cuda"), 21, 17)
    cfg = methods.get("2dgs").default_config().render
    cfg.background = (.4, .2, .6)
    cfg.depth_ratio = .65
    values = [torch.tensor(a, device="cuda", requires_grad=True) for a in (
        [[-.02, .08, 2.], [.06, .03, 1.2], [.28, -.06, 1.65], [0., 0., -.1]],
        [[.95, -.04, .05, .03], [1., .05, .13, .06], [.9, .18, -.05, .15], [1., 0., 0., 0.]],
        [[.4, .26, 0.], [.013, .022, 0.], [.42, .32, 0.], [.04, .01, 0.]],
        [.72, .85, .55, .23],
        [[.12, .4, .17], [.1, -.2, .33], [.15, .05, .65], [.38, .27, .5]],
    )]
    scene = GaussianView(*values[:4], values[4][:, None], 0)

    def run(fused):
        cfg.native_cuda = cfg.fused_rasterizer = fused
        out = SurfaceRayRenderer(cfg, mode="2dgs").render(scene, cam)
        maps = torch.cat([out.rgb, out.alpha, out.depth, out.median_depth, out.normal_numerator,
                          1000*out.distortion_l2], dim=-1)
        probe = torch.linspace(-.7, 1.4, maps.numel(), device="cuda").view_as(maps)
        grads = torch.autograd.grad((maps*probe).mean(), (*values, out.projected_means))
        return maps, grads

    ref, dr = run(False)
    got, dg = run(True)
    torch.testing.assert_close(got, ref, atol=1.e-5, rtol=2.e-4)
    for a, b in zip(dg, dr):
        assert torch.isfinite(a).all() and a.abs().max() > 0
        torch.testing.assert_close(a, b, atol=2.e-5, rtol=1.e-3)


def test_white_disk_reset_and_growth_order():
    from types import SimpleNamespace
    from splatforge.studio.methods.surface_pipeline import _patch_edit

    cfg = methods.get("2dgs").default_config()
    cfg.render.background = (1., 1., 1.)
    calls = []
    opacity = torch.nn.Parameter(torch.tensor([0., -8.]))
    opt = torch.optim.Adam([opacity])
    opacity.sum().backward()
    opt.step()
    low = float(opacity[1].detach())
    p = SimpleNamespace(config=cfg, model=SimpleNamespace(params={"opacity_logits": opacity}),
                        densifier=SimpleNamespace(after_step=lambda i, *_: calls.append(i)),
                        after_backward=lambda *_: None)
    _patch_edit(p, opt, 500, None)
    assert not calls and opacity.grad is None
    torch.testing.assert_close(opacity[0].sigmoid(), torch.tensor(.01))
    assert float(opacity[1].detach()) == low and not opt.state[opacity]["exp_avg"].any()
    _patch_edit(p, opt, 600, None)
    _patch_edit(p, opt, 15000, None)
    assert calls == [600]
