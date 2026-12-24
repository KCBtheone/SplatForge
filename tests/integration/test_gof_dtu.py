"""Small differentiable GOF oracle. No CUDA renderer in the dense calculation."""
from unittest import skipUnless

import torch

from splatforge.providers.torch.gaussian import gof_raster as gof
from splatforge.providers.torch.gaussian.reference import pixel_rays, sh_color
from splatforge.studio.cameras import Camera


def scene(device="cpu"):
    k = torch.tensor([[27., 0., 13.5], [0., 26., 10.5], [0., 0., 1.]], device=device)
    extr = torch.eye(4, device=device)
    extr[:3, :3] = torch.tensor([[.96, 0, .28], [0, 1, 0], [-.28, 0, .96]], device=device)
    camera = Camera(k, extr, 27, 21)
    rng = torch.Generator().manual_seed(74)
    # Tease apart front-to-back order, a missed tile and a sub-threshold event.
    xyz = torch.tensor([[.03, -.04, 1.8], [.15, -.21, 2.2], [-.21, .18, 1.47],
                        [-.11, -.09, 1.5], [.07, .01, 1.89], [1.1, .6, 2.45],
                        [.21, .05, 1.9], [.12, .12, .12], [20., 0., 2.]])
    n = len(xyz)
    scales = torch.rand(n, 3, generator=rng) * .22 + .11
    scales[1] = torch.tensor([.13, .25, .017])
    opacity = torch.tensor([.8, .92, .45, .95, .99, .74, .002, .84, .54])
    values = [xyz @ extr[:3, :3].cpu(), torch.randn(n, 4, generator=rng),
              scales.log(), opacity.logit(), torch.rand(n, 16, 3, generator=rng) * .25]
    return camera, [v.to(device).requires_grad_() for v in values]


def project(camera, params, **options):
    xyz, quat, log_s, logit, sh = params
    sig = xyz.new_full((len(xyz),), .013)
    scales, occ = gof.filtered(log_s.exp(), logit.sigmoid(), sig)
    colors = sh_color(sh, xyz, degree=3)
    return gof.prepare(xyz, quat, scales, occ, colors, camera, **options)


def dense(rows, screen, rect, camera):
    """Explicit per-hit probabilities and detached pair-moment objective."""
    idx = rows[:, 2].argsort(stable=True)
    items = rows.index_select(0, idx)
    p, o, factor, rgb = items.split([3, 1, 9, 3], 1)
    u = factor.reshape(-1, 3, 3)
    precision = u @ u.transpose(-1, -2)
    rays = pixel_rays(camera.K, width=camera.width, height=camera.height)
    h, w = rays.shape[:2]
    rays = rays.flatten(0, 1)
    x = torch.arange(w, device=p.device).repeat(h)
    y = torch.arange(h, device=p.device).repeat_interleave(w)
    l, t, r, b = rect[idx].unbind(1)
    mask = ((l[:, None] <= x//16) & (r[:, None] > x//16)
            & (t[:, None] <= y//16) & (b[:, None] > y//16))
    q = torch.einsum("nij,pj->npi", precision, rays)
    z = (p[:, None] * q).sum(2) / (rays * q).sum(2)
    dist = torch.einsum("npi,nij->npj", p[:, None] - rays * z[..., None], u)
    raw = o * torch.exp(-.5 * dist.square().sum(-1))
    # The authored adjoint keeps the gradient at the saturation cap.
    alpha = raw + (raw.clamp_max(.99) - raw).detach()
    alpha = torch.where(mask & (z > .2) & (alpha >= 1/255), alpha, 0.)
    next_t = (1-alpha).cumprod(0)
    alpha = torch.where(next_t >= .0001, alpha, 0.)
    if alpha.requires_grad:
        alpha.retain_grad()
    t = torch.cat((torch.ones_like(alpha[:1]), (1-alpha).cumprod(0)[:-1]))
    weights = t * alpha
    n = -q / (q.square().sum(2, keepdim=True) + 1e-7).sqrt()
    normal = (weights[..., None] * n).sum(0)
    chosen = torch.where((t > .5) & (weights > 0),
                         torch.arange(1, len(idx)+1, device=p.device)[:, None], 0).amax(0)
    mid = (z * (torch.arange(1, len(idx)+1, device=p.device)[:, None] == chosen)).sum(0)
    ndc = (100 - 20/z) / 99.8
    pair = torch.triu_indices(len(idx), len(idx), offset=1, device=p.device)
    a, b = pair.unbind(0)
    loss = ((weights[a] * weights[b]).detach() * (ndc[a]-ndc[b]).square()).sum(0)
    total = weights.sum(0)
    value = loss + (loss / (total.square()+1e-7) - loss).detach()
    image = torch.cat((weights.T @ rgb, normal, mid[:, None], total[:, None], value[:, None]), 1)
    def statistics():
        cx, cy, xx, xy, yy = screen[idx].unbind(1)
        dx, dy = x - cx[:, None], y - cy[:, None]
        a = alpha.grad * raw.detach() * (alpha.detach() > 0)
        gx = a * (dx * xx[:, None] + dy * xy[:, None]) * (.5 * w)
        gy = a * (dy * yy[:, None] + dx * xy[:, None]) * (.5 * h)
        values = torch.stack((gx.sum(1), gy.sum(1), (gx.abs()+gy.abs()).sum(1)), 1)
        return values[idx.argsort()]
    return image.view(h, w, 9), statistics


def comparison(*, quadratic=False):
    camera, left = scene("cuda")
    if quadratic:
        # Compare parameter adjoints on well-conditioned, rotated solids.
        # Thin-axis cancellation is checked against actual author values below.
        with torch.no_grad():
            left[2][1, 2] = torch.tensor(.17).log()
    right = [v.detach().clone().requires_grad_() for v in left]
    a, s, radii, rect = project(camera, left, author_scale_gradient=quadratic)
    reference, statistics = dense(a, s, rect, camera)
    b, t, radii2, rect2 = project(camera, right, author_scale_gradient=quadratic,
                                 quadratic=quadratic)
    counts = {"ray_forward": 0, "ray_backward": 0}
    result, stats = gof.raster(b, t, rect2, camera, counts, quadratic=quadratic)
    cot = torch.randn(reference.shape, generator=torch.Generator().manual_seed(513)).cuda() / 64
    reference.backward(cot)
    result.backward(cot)
    errors = {}
    def diff(name, x, y, atol=3e-4, rtol=3e-3):
        x, y = x.detach(), y.detach()
        delta = (x-y).abs()
        valid = bool(torch.isfinite(x).all() and torch.isfinite(y).all())
        bad = int((delta > atol + rtol*x.abs()).sum())
        errors[name] = dict(max_abs=float(delta.max()), bad=bad, finite=valid)
        return valid and bad == 0
    guards = dict(output=diff("output", reference, result, 3e-5, 3e-4))
    grads = [diff(name, x.grad, y.grad) for name, x, y in
             zip(("means", "quats", "log_scales", "opacities", "sh"), left, right)]
    guards["parameter_vjp"] = all(grads)
    original = statistics()
    guards["absgrad"] = diff("absgrad", original[:, 2], stats[:, 2])
    guards["densification_statistics"] = (
        diff("radii", radii, radii2) and diff("signed", original[:, :2], stats[:, :2])
        and bool(stats[:, 2].max() > 0) and bool((stats[radii == 0] == 0).all()))
    guards["finite"] = all(v["finite"] for v in errors.values())
    return guards, errors, counts


def test_analytic_peak_and_coverage():
    camera = Camera(torch.tensor([[8.,0.,.5],[0.,8.,.5],[0.,0.,1.]]), torch.eye(4), 1, 1)
    rows = torch.zeros(3, 16)
    rows[:, 2] = torch.tensor([1., 2., 3.])
    rows[:, 3] = torch.tensor([.2, .6, .7])
    rows[:, 4:13] = torch.eye(3).flatten()
    rows[:, 13:] = torch.eye(3)
    rows.requires_grad_()
    im, stat = dense(rows, torch.zeros(3,5), torch.tensor([[0,0,1,1]]).repeat(3,1), camera)
    torch.testing.assert_close(im[0,0,:8], torch.tensor([.2,.48,.224,0.,0.,-.904,2.,.904]))
    im[..., 8].sum().backward()
    assert rows.grad[:, 2].abs().sum() > 0 and not rows.grad[:, 3].any()
    assert not stat().any()


def test_gof_thin_axis_precision_and_gradient():
    camera = Camera(torch.tensor([[500.,0.,8.],[0.,500.,8.],[0.,0.,1.]]), torch.eye(4), 16, 16)
    center = torch.tensor([[0., 0., 2.]])
    scale = torch.tensor([[.04, .02, .0002]], requires_grad=True)
    row, screen, radius, _ = gof.prepare(
        center, torch.tensor([[1.,0.,0.,0.]]), scale, torch.tensor([.85]),
        torch.zeros_like(center), camera)
    factor = row[0, 4:13].view(3, 3)
    variance = .0002**2 + 1.e-7
    depth_weight = factor[2].square().sum()
    torch.testing.assert_close(depth_weight, torch.tensor(1. / variance))
    depth_weight.backward()
    torch.testing.assert_close(scale.grad, torch.tensor([[0., 0., -.0004 / variance**2]]))
    torch.testing.assert_close(screen[0, 2:], torch.tensor([.01, 0., .04]), atol=1e-8, rtol=1e-6)
    assert radius.item() == 30


def _thin_axis_response(device):
    k = torch.tensor([[1200., 0., 8.5], [0., 1200., 8.5], [0., 0., 1.]], device=device)
    camera = Camera(k, torch.eye(4, device=device), 17, 17)
    center = k.new_tensor([[.0005, 0., 1.]])
    scale = k.new_tensor([[.0004, .001, .02]], requires_grad=True)
    for author, expected in ((False, .591716), (True, .961539)):
        row, conic, _, rect = gof.prepare(
            center, k.new_tensor([[1., 0., 0., 0.]]), scale, k.new_tensor([.75]),
            k.new_tensor([[1., 0., 0.]]), camera, author_scale_gradient=author)
        if scale.is_cuda:
            image, _ = gof.raster(row, conic, rect, camera, dict(ray_forward=0, ray_backward=0))
        else:
            image, _ = dense(row, conic, rect, camera)
        red = image[8, 8, 0]
        grad, = torch.autograd.grad(red, scale)
        # Single-ray response and log-scale derivative from the reference kernel.
        torch.testing.assert_close(red, k.new_tensor(.463700), rtol=0, atol=.0001)
        torch.testing.assert_close(grad[0, 0] * scale[0, 0] / red,
                                   k.new_tensor(expected), rtol=0, atol=.0001)


def test_gof_author_scale_gradient():
    _thin_axis_response("cpu")


@skipUnless(torch.cuda.is_available(), "native CUDA required")
def test_gof_cuda_author_scale_gradient():
    _thin_axis_response("cuda")


def test_gof_quadratic_coefficients():
    camera, params = scene()
    opts = dict(author_scale_gradient=True)
    a, _, _, _ = project(camera, params, **opts)
    q, _, _, _ = project(camera, params, quadratic=True, **opts)
    # Evaluate the packed polynomial along one off-axis camera ray.
    xyz = q.new_tensor([.17, -.12, 1.90])
    x, y, z = xyz
    direct = ((xyz-a[:3, :3])[:, None] @ a[:3, 4:13].reshape(3, 3, 3)).square().sum((1, 2))
    expanded = (q[:3, 4:7] @ xyz.square() + 2 * q[:3, 7:10] @ (xyz * xyz.roll(-1))
                + 2 * (q[:3, 0]*x + q[:3, 1]*y + q[:3, 10]*z) + q[:3, 11])
    torch.testing.assert_close(direct, expanded, atol=3.e-4, rtol=3.e-5)
    torch.testing.assert_close(q[:, 2:4], a[:, 2:4])


@skipUnless(torch.cuda.is_available(), "native CUDA required")
def test_gof_cuda_quadratic():
    guards, errors, _ = comparison(quadratic=True)
    assert all(guards.values()), errors
    k = torch.tensor([[1200., 0., 8.5], [0., 1200., 8.5], [0., 0., 1.]], device="cuda")
    camera = Camera(k, torch.eye(4, device="cuda"), 17, 17)
    for depth, sz, red, gradient in (
        (1.55, .00048, .736524, [518.928, 63.0723, -1019.753]),
        (2., .00055, .454890, [320.499, 38.9546, 0.]),
        (2.5, .00074, .507454, [357.533, 43.4559, 124.377]),
    ):
        axes = k.new_tensor([[.00062, .00076, sz]], requires_grad=True)
        row, screen, _, rect = gof.prepare(
            k.new_tensor([[.00046, .00021, depth]]), k.new_tensor([[1., 0., 0., 0.]]),
            axes, k.new_tensor([.75]), k.new_tensor([[1., 0., 0.]]), camera,
            author_scale_gradient=True, quadratic=True)
        image, _ = gof.raster(row, screen, rect, camera,
                              dict(ray_forward=0, ray_backward=0), quadratic=True)
        value = image[8, 8, 0]
        torch.testing.assert_close(value, k.new_tensor(red), rtol=0, atol=.0001)
        value.backward()
        torch.testing.assert_close(axes.grad[0], k.new_tensor(gradient), rtol=.003, atol=.001)


@skipUnless(torch.cuda.is_available(), "native CUDA required")
def test_gof_quadratic_coverage_bound():
    camera = Camera(torch.eye(3, device="cuda"), torch.eye(4, device="cuda"), 1, 1)
    # a*c and b^2 nearly cancel. A hit at distance 11 must survive.
    for distance in (0., 10., 11., 12., 15., 128.):
        row = torch.tensor([[0., 0., 2., 1., 1., 1., 2.**21, 0., 0., 0.,
                             -(2.**22), 2.**23 + distance, 0., 1., 0., 0.]],
                           device="cuda", requires_grad=True)
        screen = row.new_zeros(1, 5)
        bounds = torch.tensor([[0, 0, 1, 1]], dtype=torch.int32, device="cuda")
        image, _ = gof.raster(row, screen, bounds, camera,
                              dict(ray_forward=0, ray_backward=0), quadratic=True)
        expected = row.new_tensor(-.5*distance).exp()
        if expected < 1/255:
            expected.zero_()
        red = image[0, 0, 0]
        torch.testing.assert_close(red, expected.clamp_max(.99))
        red.backward()
        torch.testing.assert_close(row.grad[0, 3], expected)


def test_physical_gradients_and_culling():
    camera, params = scene()
    p, screen, radius, rect = project(camera, params)
    assert radius[:7].min() > 0 and not radius[-2:].any()
    img, stat = dense(p, screen, rect, camera)
    img.sum().backward()
    assert all(torch.isfinite(v.grad).all() and v.grad.abs().max() > 0 for v in params)
    assert all(not v.grad[-3:].any() for v in params)
    votes = stat()
    assert votes[:, 2].max() > 0 and not votes[-3:].any()


@skipUnless(torch.cuda.is_available(), "native CUDA required")
def test_native_dtu():
    guards, errors, _ = comparison()
    assert all(guards.values()), errors


def test_studio_dtu_training_and_restore(tmp_path, monkeypatch):
    from splatforge.studio.config import load_config
    from splatforge.studio.demo import make_demo
    from splatforge.studio.methods.gof import GOF
    from splatforge.studio.trainer import restore_optimizer, optimizer_layout
    from splatforge.studio.step import StepContext

    make_demo(tmp_path, width=35, height=37, points=13, views=3)
    cfg = load_config(method="gof", overrides=[
        f"data.source={tmp_path}", "train.device=cpu", "data.downscale=1",
        "render.backend=cuda-gof-dtu", "author_recipe=true",
    ])
    p = GOF.make_pipeline(cfg)
    assert not GOF.default_config().author_recipe
    assert len(p.views) == 2 and p.renderer.sigma.min() > 0
    assert cfg.loss.geometric_start == 15000 and cfg.loss.depth_distortion == 1000
    assert cfg.model.paper_sh_lr_split and cfg.render.background == (0., 0., 0.)

    def oracle(packed, screen, rect, camera, counters):
        image, statistics = dense(packed, screen, rect, camera)
        votes = torch.zeros((len(packed), 3))
        packed.register_hook(lambda grad: (votes.copy_(statistics()), grad)[1])
        return image, votes

    monkeypatch.setattr(gof, "raster", oracle)
    optimizer = torch.optim.Adam(p.parameter_groups(), eps=1.e-15)
    assert len(optimizer.param_groups) == 8
    def step(iteration):
        return p.method.training_step(StepContext(
            p, optimizer, iteration-1, lambda: p.training_view(0), None, lambda: None))
    before = step(1)
    assert set(before.terms) == {"ssim", "appearance_l1"}
    assert p.densifier.absolute.sum() > 0 and p.densifier.observations.max() == 1
    assert all(param in optimizer.state for group in optimizer.param_groups for param in group["params"])
    saved = p.state_dict()
    other = GOF.make_pipeline(cfg)
    other.load_state_dict(saved)
    other_opt = torch.optim.Adam(other.parameter_groups(), eps=1.e-15)
    restore_optimizer(other, other_opt, dict(optimizer=optimizer.state_dict(),
                                            optimizer_layout=optimizer_layout(p, optimizer)))
    torch.testing.assert_close(other.densifier.absolute, p.densifier.absolute)
    torch.testing.assert_close(other.renderer.sigma, p.renderer.sigma)
    assert set(step(15000).terms) == {"distortion", "normal", "ssim", "appearance_l1"}


def test_gof_author_camera_order_and_resume(tmp_path):
    import random
    import pytest
    from splatforge.studio.config import load_config
    from splatforge.studio.demo import make_demo
    from splatforge.studio.methods.gof import GOF
    from splatforge.studio.gof_recipe import camera_draws
    from splatforge.studio.trainer import Trainer, check_resume_configuration

    # The first and final views are tied to the measured reference losses.
    rng = random.Random(0)
    deck = list(range(49))
    rng.shuffle(deck)
    order = [i for _ in range(613) for i in camera_draws(deck, rng)]
    assert order[:3] == [16, 25, 22] and order[29999] == 43
    assert sorted(order[49:98]) == list(range(49))
    make_demo(tmp_path, width=35, height=37, points=13, views=4)
    opts = [f"data.source={tmp_path}", "train.device=cpu", "data.downscale=1",
            "render.backend=cuda-gof-dtu", "author_recipe=true", "gof_profile=train-defaults"]
    cfg = load_config(method="gof", overrides=opts+["gof_camera_sampling=author"])
    with pytest.raises(ValueError, match="resume configuration"):
        check_resume_configuration(cfg, load_config(method="gof", overrides=opts).to_dict())
    def new():
        t = Trainer(cfg)
        t.pipeline = GOF.make_pipeline(cfg)
        return t
    def advance(t, n):
        result = []
        for _ in range(n):
            result.append(t.sample_index())
            t.order_offset += 1
        return result
    first = new()
    advance(first, 1)
    other = new()
    other.pipeline.load_state_dict(first.pipeline.state_dict())
    other.order, other.order_offset = first.order.copy(), first.order_offset
    assert advance(other, 12) == advance(first, 12)


def test_gof_benchmark_training_profile(tmp_path, monkeypatch):
    import pytest
    from splatforge.studio.config import load_config
    from splatforge.studio.demo import make_demo
    from splatforge.studio.methods.gof import GOF
    from splatforge.studio.trainer import check_resume_configuration

    make_demo(tmp_path, width=35, height=37, points=13, views=3)
    opts = [f"data.source={tmp_path}", "train.device=cpu", "data.downscale=1",
            "render.backend=cuda-gof-dtu", "author_recipe=true"]
    original = load_config(method="gof", overrides=opts)
    saved = original.to_dict()
    saved.pop("gof_profile")
    saved.pop("gof_scale_gradient")
    saved.pop("gof_ray_form")
    saved.pop("gof_camera_sampling")
    check_resume_configuration(original, saved)
    cfg = load_config(method="gof", overrides=opts + ["gof_profile=train-defaults"])
    author = load_config(method="gof", overrides=opts + [
        "gof_profile=train-defaults", "gof_scale_gradient=author"])
    assert GOF.make_pipeline(author).renderer.author_scale_gradient
    poly = load_config(method="gof", overrides=opts + [
        "gof_profile=train-defaults", "gof_scale_gradient=author", "gof_ray_form=quadratic"])
    assert GOF.make_pipeline(poly).renderer.quadratic
    with pytest.raises(ValueError, match="resume configuration"):
        check_resume_configuration(poly, author.to_dict())
    with pytest.raises(ValueError, match="quadratic"):
        load_config(method="gof", overrides=opts + ["gof_ray_form=quadratic"])
    with pytest.raises(ValueError, match="resume configuration"):
        check_resume_configuration(author, cfg.to_dict())
    with pytest.raises(ValueError, match="scale gradient"):
        load_config(method="gof", overrides=["gof_scale_gradient=author"])
    with pytest.raises(ValueError, match="scale gradient"):
        load_config(method="gof", overrides=opts + ["gof_scale_gradient=invalid"])
    with pytest.raises(ValueError, match="resume configuration"):
        check_resume_configuration(cfg, saved)
    with pytest.raises(ValueError, match="train-defaults"):
        load_config(method="gof", overrides=["gof_profile=train-defaults"])
    p = GOF.make_pipeline(cfg)
    assert not hasattr(p.model, "mapping") and len(p.parameter_groups()) == 6
    assert cfg.loss.geometric_start == 15000 and cfg.loss.depth_distortion == 100
    def oracle(packed, screen, rect, camera, counters):
        image, _ = dense(packed, screen, rect, camera)
        return image, packed.new_zeros((len(packed), 3))
    monkeypatch.setattr(gof, "raster", oracle)
    view = p.training_view(0)
    loss, terms, out = p.training_loss(view, 15000)
    assert set(terms) == {"l1", "ssim", "distortion", "normal"}
    torch.testing.assert_close(terms["l1"], (out.rgb - view["image"]).abs().mean() * (1 - cfg.loss.ssim))
    torch.testing.assert_close(terms["distortion"], out.distortion_l2.mean() * 100)
    assert loss.isfinite()


def test_dtu_growth_quantile_and_reset():
    from splatforge.studio.gof_recipe import DTUDensifier
    from splatforge.studio.methods.gof import GOF
    from splatforge.studio.model import GaussianScene

    cfg = GOF.default_config()
    model = GaussianScene(torch.eye(4, 3), torch.ones(4, 3), cfg.model, 1)
    d = DTUDensifier(cfg.densify, model, extent=1.)
    opt = torch.optim.Adam(model.parameter_groups(cfg.train))
    sum(v.sum() for v in model.params.values()).backward()
    opt.step()
    with torch.no_grad():
        model.params["log_scales"].copy_(torch.tensor([.005,.02,.01,.01]).log()[:, None])
    d.observations.fill_(1)
    d.gradient[0] = .01
    d.absolute[1] = .03
    d.grow(model, opt, 600)
    assert model.count == 6 and d.absolute.numel() == 6 and not d.observations.any()
    assert not opt.state[model.means]["exp_avg"][-3:].any()
    torch.testing.assert_close(model.scales[-2:], torch.full((2, 3), .0125))
    sigma = torch.full((model.count,), .001)
    d.reset_opacity(model, opt, sigma)
    torch.testing.assert_close(gof.filtered(model.scales, model.opacities, sigma)[1],
                               torch.full((6,), .01))
    assert not opt.state[model.params["opacity_logits"]]["exp_avg"].any()


def test_dtu_shared_edge_bisection():
    import numpy as np
    from splatforge.providers.torch.gaussian.gof_field import extract_surface

    points = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                           [1., 0., 1.], [0., 0., -1.], [1., -1., 0.]])
    cells = np.array([[0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 3, 5]], dtype=np.int32)
    calls = []
    def field(x):
        calls.append(len(x))
        return x[:, 0]
    verts, faces = extract_surface(points, cells, field(points), field)
    assert len(calls) == 9 and set(calls[1:]) == {6}
    assert len(verts) == 6 and len(faces) == 4
    assert np.max(np.abs(verts[:, 0]-.5)) <= 1/512
    a, b, c = verts[faces].transpose(1, 0, 2)
    assert (np.cross(b-a, c-a)[:, 0] > 0).all()


def test_gof_filtered_seeds_and_frustum():
    from splatforge.providers.torch.gaussian.gof_field import samples
    from splatforge.studio.gof_recipe import sampling_sigma

    k = torch.tensor([[30.,0.,16.], [0.,30.,16.], [0.,0.,1.]])
    camera = Camera(k, torch.eye(4), 32, 32)
    means = torch.tensor([[0.,0.,2.], [10.,0.,1.]])
    sigma = sampling_sigma(means, [camera])
    torch.testing.assert_close(sigma, torch.full((2,), 2 * .2**.5 / 30))
    scales, _ = gof.filtered(torch.full((2, 3), .01), torch.ones(2), sigma)
    grid = samples(means, torch.tensor([[1.,0.,0.,0.]]).repeat(2,1), scales, [camera])
    assert grid.shape == (9, 3)
    torch.testing.assert_close(grid[-1], means[0])
    torch.testing.assert_close((grid[:8] - means[0]).abs(), (3*scales[0]).expand(8, 3))


def field_check():
    """Single-lobe finite-segment analytic values and a second-view veto."""
    import numpy as np
    from splatforge.providers.torch.gaussian import gof_field as field

    camera = Camera(torch.tensor([[16.,0.,8.],[0.,16.,8.],[0.,0.,1.]], device="cuda"),
                    torch.eye(4, device="cuda"), 16, 16)
    p = torch.tensor([[0.,0.,2.]], device="cuda")
    q = p.new_tensor([[1.,0.,0.,0.]])
    scene = p, q, p.new_full((1, 3), .1), p.new_tensor([.8])
    view = field.camera_support(camera, scene)
    tests = p.new_tensor([[0.,0.,1.9], [0.,0.,2.], [0.,0.,3.], [.86,0.,2.], [0.,0.,-.1]])
    measured = field.evaluate(tests, [view])
    expected = p.new_tensor([1-.8*np.exp(-.5), .2, .2, 1., 0.])
    error = float((measured-expected).abs().max())
    other = torch.eye(4, device="cuda")
    other[0, 3] = .5
    second = field.camera_support(Camera(camera.K, other, 16, 16), scene)
    combined = field.evaluate(tests, [view, second])
    subset = field.evaluate(tests, [second])
    torch.testing.assert_close(combined, torch.maximum(measured, subset))
    assert combined[2] > measured[2]
    toy = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]], dtype=np.float32)
    cells = field.extension("cells").boundary(toy, toy[:, 0].copy(), .5)
    assert cells.shape == (1, 4) and sorted(cells[0].tolist()) == [0, 1, 2, 3]
    torch.testing.assert_close(measured, expected, atol=3e-5, rtol=3e-4)
    return error


@skipUnless(torch.cuda.is_available(), "native CUDA required")
def test_gof_native_field():
    field_check()


def _support_example():
    # Both dimensions leave a partial tile. Include two broad lobes, one
    # small enough to hit only part of a warp, and one below the alpha floor.
    w, h = 35, 19
    y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    x, y = x + .5 - w/2, y + .5 - h/2
    r2 = torch.stack([((x+i)**2+(y+j)**2)/400 for i, j in
                      ((0, 0), (-.5, -.5), (-.5, .5), (.5, -.5), (.5, .5))]).amin(0)
    # Closest distance squared of (0,0,2) from a ray (x/20, y/20, 1).
    narrow = .8 * torch.exp(-2*r2 / ((1+r2) * .18**2)) >= 1/255
    lengths = 2 + narrow.int().flatten()
    values = [i for hit in narrow.flatten().tolist() for i in ([3, 1, 0] if hit else [3, 0])]
    return w, h, lengths, torch.tensor(values, dtype=torch.int32)


def test_gof_support_fixture():
    w, h, lengths, values = _support_example()
    assert len(lengths) == w*h and lengths.sum() == len(values)
    assert lengths[0] == lengths[-1] == 2 and lengths[w*(h//2)+w//2] == 3
    assert lengths.unique().tolist() == [2, 3]


@skipUnless(torch.cuda.is_available(), "native CUDA required")
def test_gof_support_compaction():
    from splatforge.providers.torch.gaussian import gof_field

    w, h, lengths, values = _support_example()
    rows = torch.zeros((4, 16), device="cuda")
    rows[:, 2] = 2.
    rows[:, 3] = rows.new_tensor([.4, .8, .001, .1])
    rows[:, [4, 8, 12]] = rows.new_tensor([1., 1/.18, 1., 1.])[:, None]
    blocks = ((w+15)//16) * ((h+15)//16)
    offsets = torch.arange(blocks+1, device="cuda", dtype=torch.int32) * 4
    members = torch.tensor([3, 1, 2, 0], device="cuda", dtype=torch.int32).repeat(blocks)
    start, ids = gof_field.extension("field").support(
        rows, offsets, members, rows.new_tensor([20., 20.]), w, h
    )
    assert int(start[0]) == 0 and int(start[-1]) == len(ids)
    assert (start.diff().cpu() == lengths).all()
    assert (ids.cpu() == values).all()
