"""Independent numerical and failure cases for the native preview recipes."""

import numpy as np
import pytest


import torch

from splatforge.studio.cameras import Camera
from splatforge.studio.methods import methods
from splatforge.studio.methods.bound_gaussians import barycentric, matrix_quaternions
from splatforge.studio.methods.pixel_refinement import splat_pixels
from splatforge.studio.methods.surface_rays import (
    SurfaceRayRenderer,
    conditional_gaussians,
    conditional_ray,
    quadric_intersection,
    surface_quantile,
    vacancy,
)
from splatforge.studio.renderers import GaussianView, TorchRenderer, gof_screen_support
from splatforge.providers.torch.gaussian.reference import rotation_matrix


def test_vcr_dtu_uses_training_foreground_and_camera_pose():
    from types import SimpleNamespace
    from splatforge.studio.exporters import exporters

    k = torch.tensor([[4., 0., 2.], [0., 4., .5], [0., 0., 1.]])
    transform = torch.eye(4)
    transform[2, 3] = -2.
    sample = {"camera": Camera(k, transform, 4, 1),
              "mask": torch.tensor([.49, .5, 1., 1.]).reshape(1, 4, 1)}
    scene = SimpleNamespace(_inside_trans=torch.tensor([0., 0., 3.]), _inside_scale=torch.ones(3))
    z = torch.tensor([[1., 1., 2., float("nan")]])
    exporter = exporters.get("vcr-dtu")()
    filtered = exporter._bounded_depth(scene, sample, z)
    torch.testing.assert_close(filtered, torch.tensor([[0., 1., 0., 0.]]))
    assert z[0, 2] == 2.
    with pytest.raises(ValueError, match="49 native"):
        exporter.export(SimpleNamespace(config=SimpleNamespace(method="gof")), None, SimpleNamespace(kind="vcr-dtu"))


def test_vcr_dtu_opens_channel_first_renderer_output(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from splatforge.studio.exporters import exporters

    class FrameReady(Exception):
        pass

    def validate(*images, **kwargs):
        color, depth = images
        assert color.shape == (2, 3, 3) and color.flags.c_contiguous
        assert depth.shape == (2, 3) and depth.flags.c_contiguous
        assert color[1, 1].tolist() == [0, 127, 255]
        raise FrameReady

    api = SimpleNamespace(ScalableTSDFVolume=lambda **kw: None, TSDFVolumeColorType=SimpleNamespace(RGB8=1))
    geometry = SimpleNamespace(Image=lambda x: x, RGBDImage=SimpleNamespace(create_from_color_and_depth=validate))
    monkeypatch.setitem(sys.modules, "open3d", SimpleNamespace(pipelines=SimpleNamespace(integration=api), geometry=geometry))
    cfg = methods.get("vcrgaus").default_config()
    cfg.export.kind = "vcr-dtu"
    cam = Camera(torch.eye(3), torch.eye(4), 3, 2)
    sample = {"camera": cam, "mask": torch.ones(2, 3, 1)}
    data = SimpleNamespace(train_indices=range(49), config=cfg.data, sample=lambda i, d: sample)
    rgb = torch.tensor([0., .5, 1.])[:, None, None].repeat(1, 2, 3).permute(1, 2, 0)
    assert not rgb.is_contiguous()
    rendered = SimpleNamespace(rgb=rgb, depth=torch.ones(2, 3, 1), alpha=torch.ones(2, 3, 1))
    p = SimpleNamespace(config=cfg, data=data, render=lambda c: rendered, model=SimpleNamespace(device="cpu"),
                        _inside_trans=torch.zeros(3), _inside_scale=torch.full((3,), 5.))
    with pytest.raises(FrameReady):
        exporters.get("vcr-dtu")().export(p, tmp_path / "test.ply", cfg.export)


def test_gof_ndc_distortion_adjoint_and_checkpoint_defaults(tmp_path):
    from splatforge.studio.config import load_config
    from splatforge.studio.methods import recipe_for
    from splatforge.studio.methods.gof import gof_depth_statistics

    cfg = methods.get("gof").default_config()
    recipe = methods.get("gof")(cfg)
    assert cfg.render.backend == "gof-rays"
    assert recipe.photometric_only(14998) and not recipe.photometric_only(14999)
    old = recipe_for("gof", "torch").default_config()
    old.data.source = str(tmp_path)
    old.save(tmp_path / "old-gof.yml")
    restored = load_config(tmp_path / "old-gof.yml")
    assert (restored.render.backend, restored.loss.geometric_start) == ("torch", 1000)

    weights = torch.tensor([[0.4, 0.7], [0.2, 0.1]], dtype=torch.double, requires_grad=True)
    depth = torch.tensor([[1.4, 1.9], [2.3, 4.4]], dtype=torch.double, requires_grad=True)
    median, distortion = gof_depth_statistics(weights, depth)
    torch.testing.assert_close(median, torch.stack((depth[1, 0], depth[0, 1])))
    ndc_gap = (0.2 * 100 / 99.8) * (1 / depth[0] - 1 / depth[1])
    pair = (weights[0] * weights[1]).detach() * ndc_gap.square()
    torch.testing.assert_close(distortion, pair / (weights.sum(0).square() + 1e-7))
    determined = torch.autograd.grad(distortion.sum(), (depth, weights), allow_unused=True)
    torch.testing.assert_close(determined[0], torch.autograd.grad(pair.sum(), depth)[0])
    assert determined[1] is None


def test_gof_training_filter_and_restored_render(tmp_path):
    from splatforge.studio.demo import make_demo

    recipe = methods.get("gof")
    cfg = recipe.default_config()
    cfg.data.source = str(make_demo(tmp_path / "scene", width=19, height=17, views=3, points=16))
    cfg.data.downscale, cfg.data.init_points = 1, 16
    cfg.train.device = "cpu"
    train = recipe.make_pipeline(cfg)
    sample = train.data.sample(0)
    raw = train.model.scales
    filtered = train.gaussian_view()
    assert train.filter_sigma.shape == (len(raw),) and train.filter_sigma.min() > 0
    assert (filtered.scales > raw).all() and (filtered.opacities < train.model.opacities).all()
    adam = torch.optim.Adam(train.parameters(), lr=1e-4)
    loss, terms, _ = train.training_loss(sample, 14999)
    assert set(terms) >= {"photometric", "normal_consistency", "depth_distortion"}
    loss.backward()
    assert torch.isfinite(train.model.means.grad).all()
    adam.step()
    train.after_step(cfg.densify.reset_opacity_every, adam)
    assert train.gaussian_view().opacities.max() <= 0.010001
    saved = train.state_dict()
    recovered = recipe.make_pipeline(cfg)
    recovered.load_state_dict(saved)
    torch.testing.assert_close(recovered.filter_sigma, train.filter_sigma)
    torch.testing.assert_close(recovered.render(sample["camera"]).rgb, train.render(sample["camera"]).rgb)


def camera(dtype=torch.float64):
    return Camera(
        torch.tensor([[9.0, 0, 2.5], [0, 9.0, 2.5], [0, 0, 1]], dtype=dtype),
        torch.eye(4, dtype=dtype),
        5,
        5,
    )


@pytest.mark.parametrize(
    "sx,sy,sz",
    [(1.0, 0.7, 0.35), (-1.0, 0.7, 0.35), (1.0, -0.7, -0.35), (1.0, 0.7, 0.0)],
)
def test_quadric_hit_distance_normal_and_vjp(sx, sy, sz):
    o = torch.tensor([[[0.17, -0.13, -1.7]]], dtype=torch.double, requires_grad=True)
    d = torch.tensor([[[0.06, 0.04, 1.0]]], dtype=torch.double, requires_grad=True)
    s = torch.tensor([[sx, sy, sz]], dtype=torch.double, requires_grad=True)

    def op(a, b, c):
        z, cost, n, good = quadric_intersection(a, b, c, 0.01, 10.0, 3.0)
        assert good.all()
        return z, cost, n

    z, cost, n = op(o, d, s)
    hit = (o + z[..., None] * d).detach().numpy().ravel()
    k = sz * np.sign([sx, sy]) / np.square([sx, sy])
    np.testing.assert_allclose(hit[2], k @ hit[:2] ** 2, atol=1e-10)
    r = np.linalg.norm(hit[:2])
    from scipy.integrate import quad

    arc = quad(lambda v: np.sqrt(1 + (2 * (k @ (hit[:2] / r) ** 2) * v) ** 2), 0, r)[0]
    np.testing.assert_allclose(
        cost.item(), (arc / r) ** 2 * np.sum((hit[:2] / [sx, sy]) ** 2), rtol=1e-7
    )
    np.testing.assert_allclose(
        n.detach().numpy().ravel(), [*(2 * k * hit[:2]), -1], atol=1e-9
    )
    assert torch.autograd.gradcheck(op, (o, d, s), fast_mode=True)


def test_quadric_second_hit_and_parallel_miss():
    # z=x^2, ray x=-2+t, z=.25. Near clipping removes the first root.
    args = [
        torch.tensor(v, dtype=torch.double)
        for v in ([[-2.0, 0.0, 0.25]], [[[1.0, 0.0, 0.0]]], [[1.0, 1.0, 1.0]])
    ]
    z, _, _, ok = quadric_intersection(*args, 2.0, 9.0, 3.0)
    assert ok.item() and z.item() == pytest.approx(2.5)
    args[2][:, 2] = 0
    assert not quadric_intersection(*args, 0.01, 9.0, 3.0)[-1].item()


@pytest.mark.parametrize("mode", ["sof", "gggs"])
def test_quantile_outside_clipping_interval(mode):
    peak = torch.tensor([[2.0]], dtype=torch.double, requires_grad=True)
    precision = torch.ones_like(peak)
    alpha = torch.full_like(peak, 0.9)
    for near, far in ((0.01, 0.05), (8.0, 10.0)):
        z = surface_quantile(peak, precision, alpha, mode, near, far)
        assert z.item() == 0
        assert torch.autograd.grad(z.sum(), peak)[0].item() == 0


def test_axial_quadric_keeps_linear_hit():
    s = torch.tensor([[0.32, 0.46, 0.11]], dtype=torch.double)
    o = torch.tensor([[[-0.14, 0.1, -2.2]]], dtype=torch.double)
    d = torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.double)
    z, _, _, hit = quadric_intersection(o, d, s, 0.01, 100.0, 3.0)
    assert hit.item()
    assert z.item() == pytest.approx(
        2.2 + 0.11 * ((0.14 / 0.32) ** 2 + (0.1 / 0.46) ** 2)
    )


@pytest.mark.parametrize("mode", ["sof", "gggs"])
@pytest.mark.parametrize("offset", [-0.3, 0.4])
def test_stochastic_field_and_true_quantile_vjp(mode, offset):
    p = torch.tensor([[2.0 + offset, 2.7]], dtype=torch.double, requires_grad=True)
    c = torch.tensor([[7.0, 12.0]], dtype=torch.double, requires_grad=True)
    a = torch.tensor([[0.66, 0.58]], dtype=torch.double, requires_grad=True)

    def fn(p, c, a):
        return surface_quantile(p, c, a, mode, 0.01, 10.0)

    root = fn(p, c, a)
    assert root.item() > 0
    torch.testing.assert_close(
        vacancy(root, p, c, a, mode).prod(-1),
        torch.tensor([0.5], dtype=torch.double),
        atol=1e-8,
        rtol=0,
    )
    assert torch.autograd.gradcheck(fn, (p, c, a), eps=2e-5, atol=5e-5, rtol=2e-3)
    assert fn(p, c, a * 0.05).item() == 0.0
    with torch.no_grad():
        assert vacancy(p - 20, p, c, a, mode).min() > 0.99999
        torch.testing.assert_close(vacancy(p + 20, p, c, a, mode), 1 - a)


@pytest.mark.parametrize("mode", ["2dgs", "qgs", "sof", "gggs"])
def test_ordered_occlusion_and_render_gradients(mode):
    cam = camera()
    settings = methods.get(mode).default_config().render
    if mode in ("qgs", "sof"):
        # Exercise the mathematical derivative; the CUDA training adjoint is
        # checked directly against the compiled kernel in the paired tests.
        settings.behavior = "preview"
    renderer = SurfaceRayRenderer(settings, mode=mode)

    def render(means, scales, quats, opacity, color):
        scene = GaussianView(means, quats, scales, opacity, color[:, None], 0)
        scene.signed_scales = scales
        o = renderer.render(scene, cam)
        return torch.cat((o.rgb[2, 2], o.depth[2, 2], o.alpha[2, 2], o.normals[2, 2]))

    args = [
        torch.tensor(value, dtype=torch.double, requires_grad=True)
        for value in (
            [[0.09, -0.02, 2.0], [-0.05, 0.035, 2.8]],
            [[0.5, 0.45, 0.08], [0.64, 0.58, 0.12]],
            [[1.0, 0.03, 0.04, 0.02], [1.0, -0.03, 0.01, 0.04]],
            [0.72, 0.64],
            [[0.8, 0.2, 0.1], [-0.25, 0.3, 0.45]],
        )
    ]
    assert torch.autograd.gradcheck(
        render, tuple(args), fast_mode=True, eps=1e-5, atol=2e-4, rtol=2e-3
    )
    out = render(*args)
    reversed_out = render(*(x.flip(0) for x in args))
    torch.testing.assert_close(out, reversed_out, atol=1e-7, rtol=1e-7)
    zero = torch.zeros_like(args[3])
    empty = render(*args[:3], zero, args[4])
    assert empty[3:5].eq(0).all()


@pytest.mark.parametrize("count", [1, 3, 4, 6])
def test_bound_points_follow_vertices_and_frame(count):
    v = torch.tensor(
        [[0.0, 0.0, 1.0], [1.2, 0.1, 1.1], [0.03, 0.9, 1.3]],
        dtype=torch.double,
        requires_grad=True,
    )
    w = barycentric(count, v)
    assert (w > 0).all() and torch.allclose(w.sum(-1), torch.ones_like(w[:, 0]))
    q = torch.tensor(
        [[0.01, 1.0, 0.03, -0.02], [1.0, 0.1, -0.7, 0.4]],
        dtype=torch.double,
        requires_grad=True,
    )

    def rotation(q):
        return rotation_matrix(matrix_quaternions(rotation_matrix(q)))

    torch.testing.assert_close(rotation(q), rotation_matrix(q))
    assert torch.autograd.gradcheck(rotation, (q,), fast_mode=True)
    shift = v.new_tensor([0.4, -0.2, 0.1])
    torch.testing.assert_close(w @ (v + shift), w @ v + shift)
    assert torch.autograd.gradcheck(lambda x: w @ x, (v,))


def test_pixel_splat_visibility_color_and_vjp():
    cam = camera()
    xyz = torch.tensor(
        [[0.045, -0.04, 1.7], [0.08, -0.08, 3.0]],
        dtype=torch.double,
        requires_grad=True,
    )
    colors = torch.tensor(
        [[0.9, 0.1, 0.2], [0.1, 0.3, 0.8]], dtype=torch.double, requires_grad=True
    )

    def fn(x, c):
        rgb, depth, mass = splat_pixels(x, c, cam, cam.K, (5, 5), 0.77)
        return rgb[2, 2], depth[2, 2], mass[2, 2]

    rgb, depth, alpha = fn(xyz, colors)
    assert rgb[0] > rgb[2] and 1.7 < depth.item() < 3 and 0 < alpha < 1
    assert torch.autograd.gradcheck(fn, (xyz, colors), fast_mode=True)
    torch.testing.assert_close(fn(xyz.flip(0), colors.flip(0))[0], rgb)
    assert fn(-xyz, colors)[2].item() == 0


@pytest.mark.parametrize(
    "name,backend",
    [
        ("qgs", "surface-rays"),
        ("2dgs", "surface-rays"),
        ("sof", "surface-rays"),
        ("gggs", "surface-rays"),
        ("pagas", "pixel-gaussians"),
        ("softgs", "softgs-charts"),
        ("sugar", "torch"),
        ("gsdf", "torch"),
        ("gof", "gof-rays"),
        ("milo", "torch-batched"),
    ],
)
def test_registry_owned_default(name, backend):
    assert methods.get(name).default_config().render.backend == backend


@pytest.mark.parametrize("mode", ["sof", "gggs"])
def test_one_gaussian_surface_depth(mode):
    # Along an axial ray the depth profile is a 1-D Gaussian. Evaluate the
    # closed-form median separately on either side of the stochastic peak.
    cam = camera()
    settings = methods.get(mode).default_config().render
    render = SurfaceRayRenderer(settings, mode=mode)
    means = torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.double)
    rot = means.new_tensor([[1.0, 0.0, 0.0, 0.0]])
    scale = means.new_tensor([[0.4, 0.3, 0.2]])
    for a in (0.2, 0.65, 0.9):
        view = GaussianView(
            means, rot, scale, means.new_tensor([a]), means.new_zeros((1, 1, 3)), 0
        )
        maps = render.render(view, cam)
        if mode == "sof":
            # SOF adds 1e-7 to each variance before inversion.
            axial_sigma = np.sqrt(0.2**2 + 1.e-7)
            z = 2.0 if a < 0.5 else 2 - axial_sigma * np.sqrt(-2 * np.log(0.5 / a))
            occupancy = min(a, 0.5)
        elif a < 0.55:
            z, occupancy = 0.0, a
        elif a > 0.75:
            z, occupancy = 2 - 0.2 * np.sqrt(-2 * np.log(0.75 / a)), a
        else:
            z = 2 + 0.2 * np.sqrt(-2 * np.log((1 - 4 * (1 - a) ** 2) / a))
            occupancy = a
        assert maps.depth[2, 2].item() == pytest.approx(z, abs=1e-7)
        assert maps.alpha[2, 2].item() == pytest.approx(occupancy, abs=1e-7)


def test_perspective_ellipse_bounds_from_disc_rim():
    from splatforge.studio.methods.surface_rays import disk_footprint

    cam = camera()
    center = cam.K.new_tensor([[0.04, 0.12, 1.3]])
    basis = rotation_matrix(cam.K.new_tensor([[0.95, 0.12, 0.21, -0.05]]))
    scales = cam.K.new_tensor([[0.18, 0.16, 0.0]])
    mid, rad, _ = disk_footprint(center, basis, scales, cam.K, 3.0)
    theta = torch.linspace(0, 2 * torch.pi, 4097, dtype=torch.double)
    local = 3 * torch.stack((theta.cos(), theta.sin()), -1) * scales[0, :2]
    xyz = center + local @ basis[0, :, :2].T
    uv = (xyz @ cam.K.T)[:, :2] / xyz[:, 2:]
    torch.testing.assert_close(mid[0], (uv.amin(0) + uv.amax(0)) / 2, atol=2e-6, rtol=0)
    assert (uv - mid).abs().max() <= rad[0]


def test_unobserved_cells_do_not_close_a_mesh_at_the_camera_edge():
    from splatforge.studio.methods.stochastic_mesh import observed_cells

    cam = camera()
    points = cam.K.new_tensor(
        [
            [0.0, 0.0, 2.0],
            [0.1, 0.0, 2.0],
            [0.0, 0.1, 2.0],
            [0.1, 0.1, 2.1],
            [9.0, 0.0, 2.0],
            [0.1, 0.0, -2.0],
        ]
    )
    cells = np.array([[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 2, 5]])
    np.testing.assert_array_equal(
        observed_cells(points, cells, [cam], 0.01, 10.0), cells[:1]
    )


def test_gggs_thin_ellipse_matches_principal_axis_cost_and_scale_gradient():
    center = torch.tensor([[0.0, 0.0, 2.0]])
    basis = rotation_matrix(torch.tensor([[0.92387953, 0.0, 0.0, 0.38268343]]))
    scales = torch.tensor([[1.0, 1e-4, 1e-4]], requires_grad=True)
    rays = torch.tensor([[0.1, 0.1, 1.0], [0.1, 0.10001, 1.0]])
    params = conditional_gaussians(center, basis, scales, near=0.2)
    cost, depth, _, _ = conditional_ray(rays, params)
    # On a front-facing ellipse the lateral displacement at z=2 is 2*(u,v).
    xy = torch.linalg.solve(basis[0, :2, :2].double(), 2 * rays[:, :2].double().T).T
    expected = (xy / scales[0, :2].double()).square().sum(-1)
    torch.testing.assert_close(cost[:, 0].double(), expected, atol=1e-5, rtol=5e-4)
    torch.testing.assert_close(depth[:, 0], 2 / rays.norm(dim=-1))
    actual_grad = torch.autograd.grad(cost.sum(), scales)[0]
    expected_grad = torch.autograd.grad(expected.sum(), scales)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-4, rtol=2e-3)


@pytest.mark.parametrize("eps2d", [0.0, 0.3])
def test_gof_projected_support_preserves_thin_ellipse_area(eps2d):
    scales = torch.tensor([[1.0, 1e-4, 1e-4]], requires_grad=True)
    basis = rotation_matrix(torch.tensor([[0.92387953, 0.0, 0.0, 0.38268343]]))
    projected = 6 * basis[:, :2, :] * scales[:, None, :]
    _, factor = gof_screen_support(projected, eps2d)
    # Rotating in the image plane preserves the eigenvalues of the ellipse.
    variances = (6 * scales[0, :2].double()).square()
    expected = (variances.prod() / ((variances + eps2d).prod() + 1e-6) + 1e-6).sqrt()
    torch.testing.assert_close(factor[0].double(), expected, atol=1e-7, rtol=2e-6)
    grad = torch.autograd.grad(factor.sum(), scales)[0]
    reference_grad = torch.autograd.grad(expected, scales)[0]
    torch.testing.assert_close(grad, reference_grad, atol=1e-6, rtol=2e-5)


@pytest.mark.parametrize("mixed", [False, True], ids=["single", "mixed-scales"])
def test_gof_diagonal_thin_axis_quaternion_adjoint(mixed):
    renderer = TorchRenderer(methods.get("gof").default_config().render, mode="gof")
    base = torch.tensor([[0.92387953, 0.0, 0.0, 0.38268343]], dtype=torch.float32)
    intrinsics = torch.tensor([[12.0, 0, 3.5], [0, 12.0, 3.5], [0, 0, 1]])
    centers = torch.tensor([[0.15, -0.06, 2.3], [0.0, 0.0, 2.0]])
    widths = torch.tensor([[0.3, 0.28, 0.2], [1.0, 1e-4, 1e-4]])
    opacity = torch.tensor([0.45, 0.8])

    def evaluate(q):
        first = 0 if mixed else 1
        quats = torch.cat((q.new_tensor([[1.0, 0.0, 0.0, 0.0]]), q))[first:]
        cam = Camera(intrinsics.to(q), torch.eye(4).to(q), 7, 7)
        scene = GaussianView(
            centers[first:].to(q), quats, widths[first:].to(q), opacity[first:].to(q),
            q.new_zeros((len(quats), 1, 3)), 0,
        )
        maps = renderer.render(scene, cam)
        assert maps.alpha.dtype == maps.depth.dtype == maps.normals.dtype == q.dtype
        return maps.alpha.mean() + maps.depth.mean() + maps.normals.mean(), maps.alpha > 0

    q = base.clone().requires_grad_()
    loss, visible = evaluate(q)
    actual, = torch.autograd.grad(loss, q)
    # Start the FP64 differences from exactly the stored FP32 quaternion.
    h = 1e-7
    difference = []
    for direction in torch.eye(4, dtype=torch.float64):
        plus, plus_visible = evaluate(base.double() + h * direction)
        minus, minus_visible = evaluate(base.double() - h * direction)
        assert torch.equal(visible, plus_visible) and torch.equal(visible, minus_visible)
        difference.append((plus - minus) / (2 * h))
    torch.testing.assert_close(actual[0].double(), torch.stack(difference), atol=2e-6, rtol=3e-4)


def test_gof_thin_variance_in_training_and_mesh():
    from splatforge.gaussian import SurfaceOperators
    from splatforge.studio.methods.gof_mesh import GOFField

    cam = Camera(torch.tensor([[500., 0., 3.5], [0., 500., 3.5], [0., 0., 1.]]),
                 torch.eye(4), 7, 7)
    xyz = torch.tensor([[.0002, 0., 2.]])
    view = GaussianView(xyz, torch.tensor([[1., 0., 0., 0.]]),
                        torch.tensor([[.0002, .02, .02]]), torch.tensor([.8]),
                        torch.zeros(1, 1, 3), 0)
    cfg = methods.get("gof").default_config()
    rendered = TorchRenderer(cfg.render, mode="gof").render(view, cam)
    field = GOFField(view, [cam], cfg, SurfaceOperators())
    # A ray along camera Z misses the Gaussian centre by one raw width.
    # The projected area is independent of the additive ray variance.
    expected = .8 * np.exp(-.5 * .0002**2 / (.0002**2 + 1.e-7))
    assert rendered.alpha[3, 3].item() == pytest.approx(expected, rel=2e-5)
    assert field(torch.tensor([[0., 0., 2.5]])).item() == pytest.approx(expected, rel=2e-5)


def test_gof_thin_splat_depth_and_gradients():
    renderer = TorchRenderer(methods.get("gof").default_config().render, mode="gof")

    def evaluate(dtype):
        cam = Camera(
            torch.tensor([[12, 0, 3.5], [0, 12, 3.5], [0, 0, 1]], dtype=dtype),
            torch.eye(4, dtype=dtype), 7, 7,
        )
        means = cam.K.new_tensor([[0.03, 0.01, 2.0]], requires_grad=True)
        quats = cam.K.new_tensor([[0.92387953, 0.38268343, 0.0, 0.0]], requires_grad=True)
        scales = cam.K.new_tensor([[0.45, 0.35, 1e-5]], requires_grad=True)
        view = GaussianView(means, quats, scales, cam.K.new_tensor([0.8]),
                            cam.K.new_tensor([[[0.1, 0.2, 0.3]]]), 0)
        maps = renderer.render(view, cam)
        loss = maps.alpha.mean() + maps.depth.mean() + maps.normals.mean()
        gradients = torch.autograd.grad(loss, (means, quats, scales))
        return maps, gradients

    maps, gradients = evaluate(torch.float32)
    reference, reference_gradients = evaluate(torch.float64)
    # At this tilt the limiting plane satisfies z-y=2.0-0.01.
    assert maps.depth[2, 2].item() == pytest.approx(1.99 / (1 + 1 / 12), abs=2e-6)
    assert maps.alpha[2, 2].item() > 0.5
    for value, expected in zip((maps.alpha, maps.depth, maps.normals, *gradients),
                               (reference.alpha, reference.depth, reference.normals, *reference_gradients)):
        torch.testing.assert_close(value.double(), expected, atol=2e-6, rtol=3e-4)


@pytest.mark.parametrize("mode", ["2dgs", "qgs", "sof", "gggs", "gof"])
@pytest.mark.parametrize("count", [0, 1])
def test_fully_culled_tile_backpropagates_zero(mode, count):
    cam = camera()
    cfg = methods.get(mode).default_config().render
    means = cam.K.new_tensor([[0.0, 0.0, -20.0]]).expand(count, -1).requires_grad_()
    view = GaussianView(
        means,
        cam.K.new_tensor([[1.0, 0.0, 0.0, 0.0]]).expand(count, -1).requires_grad_(),
        cam.K.new_full((count, 3), 0.1, requires_grad=True),
        cam.K.new_full((count,), 0.4, requires_grad=True),
        cam.K.new_zeros((count, 1, 3), requires_grad=True),
        0,
    )
    view.signed_scales = view.scales
    cfg.background = (0.25, 0.5, 0.75)
    cls = TorchRenderer if mode == "gof" else SurfaceRayRenderer
    maps = cls(cfg, mode=mode).render(view, cam)
    assert not maps.alpha.any() and not maps.depth.any()
    torch.testing.assert_close(maps.rgb, maps.rgb.new_tensor(cfg.background).expand_as(maps.rgb))
    inputs = (view.means, view.quats, view.scales, view.opacities, view.sh)
    for grad in torch.autograd.grad(maps.rgb.sum(), inputs):
        torch.testing.assert_close(grad, torch.zeros_like(grad))
