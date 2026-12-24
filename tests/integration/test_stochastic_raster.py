"""Check GGGS compositing, conditional depth lookups and DTU appearance."""

import pytest
import torch

from splatforge.studio.cameras import Camera
from splatforge.studio.methods import methods
from splatforge.studio.renderers import GaussianView


def test_gggs_uses_two_exposure_parameters_per_view():
    from splatforge.studio.methods.surface_pipeline import StochasticGaussians

    cfg = methods.get("gggs").default_config()
    cfg.model.appearance = cfg.model.paper_sh_lr_split = True
    cfg.train.features_lr = .0013
    scene = StochasticGaussians(torch.eye(3), torch.full((3, 3), .6), cfg.model, 4)
    assert scene.appearance.shape == (4, 2)
    with torch.no_grad():
        scene.appearance[1] = torch.tensor([.4, -.03])
    rgb = torch.tensor([.5, .3, .1])
    torch.testing.assert_close(scene.compensate(rgb, 1), rgb*torch.tensor(.4).exp()-.03)
    torch.testing.assert_close(scene.compensate(rgb, 2), rgb)
    rates = {g["name"]: g["lr"] for g in scene.parameter_groups(cfg.train)}
    assert rates["sh_dc"] == .0013 and rates["sh_rest"] == .00011 and rates["appearance"] == .001


def test_gggs_small_absolute_outlier_splits_beside_an_ordinary_clone():
    from splatforge.studio.methods.stochastic_filter import StochasticDensifier
    from splatforge.studio.methods.surface_pipeline import StochasticGaussians

    cfg = methods.get("gggs").default_config()
    scene = StochasticGaussians(torch.eye(3), torch.full((3, 3), .6), cfg.model, 2)
    with torch.no_grad():
        scene.params["log_scales"].fill_(-6.)
    opt = torch.optim.Adam(scene.parameter_groups(cfg.train))
    d = StochasticDensifier(cfg.densify, scene)
    d.gradient[0] = .001
    d.absolute[:] = torch.tensor([.001, .003, 0.])
    d.observations.fill_(1.)
    d.grow(scene, opt, 600)
    assert scene.count == 5 and d.absolute.shape == (5,)
    assert d.absolute.count_nonzero() == 0
    torch.testing.assert_close(scene.scales[-2:], scene.scales[:2]/1.6)


def test_fused_projection_requires_gggs_renderer(tmp_path):
    cfg = methods.get("gggs").default_config()
    cfg.data.source = str(tmp_path)
    cfg.render.fused_projection = True
    with pytest.raises(ValueError, match="fused_projection"):
        cfg.validate()


def _scene():
    cam = Camera(torch.tensor([[30., 0., 10.], [0., 28., 8.5], [0., 0., 1.]], device="cuda"),
                 torch.eye(4, device="cuda"), 20, 17)
    t = torch.arange(31, device="cuda") / 30.
    fields = [
        torch.stack((.21*(31*t).cos(), .13*(33*t).sin(), 1.6 + .26*(13*t).cos()+t*.34), 1),
        torch.stack((1+t*.01, -.08+t*.2, .12-t*.1, .12*t), 1),
        torch.stack((.19+t*.02, .23-t*.09, .18+t*.045), 1),
        .13+.19*t, torch.stack((.14+.4*t, .08*t, .1+.5*t), 1),
    ]
    for a in fields:
        a.requires_grad_()
    return cam, fields, GaussianView(*fields[:4], fields[4][:, None], 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GGGS CUDA")
def test_gggs_projection_on_thin_and_clipped_splats():
    from splatforge.studio.methods.surface_rays import conditional_gaussians
    from splatforge.providers.torch.gaussian.stochastic_raster import project_stochastic
    from splatforge.providers.torch.gaussian.reference import rotation_matrix

    t = torch.linspace(0., 1., 91, device="cuda")
    c = torch.stack((t-.5, .3*(t*21).sin(), t+.7), 1).requires_grad_()
    q = torch.stack((t+.1, .4-t, (3*t).sin(), (.8*t).cos()), 1).requires_grad_()
    s = torch.stack((.015+t*.03, .045-t*.01, .0006+.0003*t), 1).requires_grad_()
    rot = rotation_matrix(t.new_tensor([[.76, .25, .33, -.03]]))[0]
    limit = t.new_tensor([.26, .22])
    ref = conditional_gaussians(c, rot @ rotation_matrix(q), s, .2, training_adjoint=True, view_limit=limit)
    got = project_stochastic(c, q, s, rot, limit, .2)
    torch.testing.assert_close(ref, got, rtol=5e-4, atol=3e-5)
    probes = tuple(torch.linspace(-1., 1., x.numel(), device="cuda").view_as(x) /
                   x.detach().abs().mean().clamp_min(.01) for x in ref)
    a = torch.autograd.grad(ref, (c, q, s), probes)
    b = torch.autograd.grad(got, (c, q, s), probes)
    for x, y in zip(a, b):
        assert torch.isfinite(y).all()
        assert (x-y).norm() < 5.e-4*x.norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GGGS CUDA")
@pytest.mark.parametrize("fast", [False, True])
def test_gggs_conditional_fields_and_screen_votes(fast):
    from splatforge.studio.methods.surface_rays import SurfaceRayRenderer

    cam, fields, scene = _scene()
    cfg = methods.get("gggs").default_config().render
    cfg.native_cuda = True

    def run(fused):
        cfg.fused_rasterizer = fused
        cfg.fused_projection = fast and fused
        renderer = SurfaceRayRenderer(cfg, mode="gggs")
        out = renderer.render(scene, cam)
        maps = torch.cat((out.rgb, out.alpha, out.normal_numerator, out.depth,
                          out.distortion_l2 * 100), -1)
        assert (out.depth > 0).sum() > 40
        probe = torch.linspace(-.6, .9, maps.numel(), device="cuda").view_as(maps)
        grads = torch.autograd.grad((maps * probe).mean(), fields)
        if fused:
            votes = out.projected_means.gof_statistics
            assert votes[:, 2].max() > 0 and torch.isfinite(votes).all()
            early = renderer.render_training(scene, cam, geometric=False)
            torch.testing.assert_close(early.rgb, out.rgb)
            assert early.depth.count_nonzero() == 0
        return maps, grads

    ref, dr = run(False)
    got, dg = run(True)
    torch.testing.assert_close(got, ref, atol=3.e-5, rtol=3.e-4)
    for a, b in zip(dg, dr):
        assert torch.isfinite(a).all() and a.abs().max() > 0
        torch.testing.assert_close(a, b, atol=2.e-5, rtol=2.e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GGGS CUDA")
@pytest.mark.parametrize("fast", [False, True])
def test_gggs_subpixel_depth_and_both_derivatives(fast):
    from splatforge.studio.gggs_multiview import sample_solid
    from splatforge.providers.torch.gaussian.stochastic_raster import query_stochastic

    cam, fields, scene = _scene()
    j = torch.arange(51, device="cuda", dtype=torch.float32)
    target = torch.stack((j*.041-.91, .24*j.cos(), 1.8+.21*j.sin()), -1).requires_grad_()
    ref, valid = sample_solid(scene, cam, target, 10000)
    result, inside = query_stochastic(scene, cam, target, fused_projection=fast)
    assert 5 < inside.sum() < len(j) and (inside == valid).all()
    torch.testing.assert_close(ref, result, atol=3.e-5, rtol=3.e-4)
    args = [target, *fields[:4]]
    for a, b in zip(torch.autograd.grad(result.mean(), args), torch.autograd.grad(ref.mean(), args)):
        assert torch.isfinite(a).all() and a.abs().max() > 0
        torch.testing.assert_close(a, b, atol=2.e-5, rtol=2.e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GGGS CUDA")
def test_gggs_half_pixel_warp_and_plane_gradients():
    from splatforge.studio.gggs_multiview import _cuda_correlation, patch_correlation

    def view(width, height, f):
        K = torch.tensor([[f, 0., width/2], [0., f+2, height/2], [0., 0., 1.]], device="cuda")
        return Camera(K, torch.eye(4, device="cuda"), width, height)

    c1, c2 = view(44, 35, 55.), view(48, 37, 59.)
    move = torch.eye(4, device="cuda")
    move[:3, 3] = move.new_tensor([.093, -.02, -.012])
    y, x = torch.meshgrid(torch.arange(37, device="cuda"), torch.arange(48, device="cuda"), indexing="ij")
    a = (.2*(.43*x+.61*y).sin()+.41).unsqueeze(-1)
    b = (.41*(.51*x+.25*y).cos()+.5).unsqueeze(-1)
    pixels = torch.cartesian_prod(x[0, :44:4], y[:35:4, 0]).float()
    depth = torch.linspace(.9, 1.4, len(pixels), device="cuda", requires_grad=True)
    normal = move.new_tensor([.1, -.21, -.95]).repeat(len(depth), 1).requires_grad_()
    args = depth, normal, pixels, c1, c2, move, a[:35, :44], b
    ref, good = patch_correlation(*args)
    fused, got = _cuda_correlation(*args)
    assert (got == good).all() and 0 < got.sum() < len(depth)
    torch.testing.assert_close(ref, fused, atol=3.e-5, rtol=3.e-4)
    for dr, df in zip(torch.autograd.grad(ref.mean(), args[:2]), torch.autograd.grad(fused.mean(), args[:2])):
        assert df.abs().max() > 0
        torch.testing.assert_close(dr, df, atol=1.e-5, rtol=5.e-3)
