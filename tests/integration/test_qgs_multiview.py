import math
from types import SimpleNamespace

import pytest
import torch

from splatforge.providers.torch.gaussian.reference import pixel_rays
from splatforge.studio.cameras import Camera
from splatforge.studio.methods.surface_splats import QGS
from splatforge.studio.multiview import multiview_losses, surface_neighbors
from splatforge.studio.qgs_multiview import _patch_errors


def camera(x, angle=0., size=9):
    transform = torch.eye(4, dtype=torch.float64)
    theta = math.radians(angle)
    rotation = transform.new_tensor([[math.cos(theta), 0., math.sin(theta)], [0., 1., 0.],
                                     [-math.sin(theta), 0., math.cos(theta)]])
    transform[:3, :3] = rotation
    transform[:3, 3] = -rotation[:, 0] * x
    K = transform.new_tensor([[6., 0., size / 2], [0., 6., size / 2], [0., 0., 1.]])
    return Camera(K, transform, size, size)


def pair(source_depth, target_depth, *, size=9, texture=True):
    cameras = [camera(0., size=size), camera(.2, size=size)]
    pixels = torch.arange(size * size, dtype=torch.float64).reshape(size, size, 1)
    image = torch.cat([torch.sin(pixels * t) for t in (.15, .19, .07)], dim=-1) * .4 + .5
    if not texture:
        image.zero_()
    samples = [dict(index=i, camera=cam, image=image, mask=torch.ones_like(pixels)) for i, cam in enumerate(cameras)]
    data = SimpleNamespace(train_indices=[0, 1], frames=[SimpleNamespace(camera=cam) for cam in cameras],
                           sample=lambda i, device: samples[i])
    cfg = QGS.default_config()
    cfg.loss.patch_radius = 1
    pipe = SimpleNamespace(config=cfg, data=data, model=SimpleNamespace(device="cpu"),
                           ops=lambda key, *args, **kw: pixel_rays(*args, **kw),
                           render=lambda cam: SimpleNamespace(depth=target_depth.expand(size, size, 1)))
    return pipe, samples[0], SimpleNamespace(depth=source_depth.expand(size, size, 1))


def test_neighbors_require_angle_baseline_and_limit():
    xs = [0., .01, 1.5, .02, .35, .23, .14, .16, .17, .18, .19, .20, .21]
    frames = [SimpleNamespace(camera=camera(x, 40. if i == 3 else 0.)) for i, x in enumerate(xs)]
    data = SimpleNamespace(train_indices=list(range(len(frames))), frames=frames)
    assert surface_neighbors(data, 0) == [6, 7, 8, 9, 10, 11, 12, 5]
    assert surface_neighbors(data, 3) == []


@pytest.mark.parametrize(("step", "active"), [(6999, False), (7000, True), (29998, True), (29999, False)])
def test_geometry_schedule_and_closed_form_depth_vjp(step, active):
    a, b = [torch.tensor(z, dtype=torch.float64, requires_grad=True) for z in (2., 2.2)]
    pipe, source, result = pair(a, b, texture=False)
    terms = multiview_losses(pipe, source, result, step)
    if not active:
        assert terms == {}
        return
    assert set(terms) == {"multiview_geometry"}
    error = 6. * .2 * (1 / a - 1 / b)
    expected = .03 * error * (-error.detach()).exp()
    torch.testing.assert_close(terms["multiview_geometry"], expected)
    for actual, target in zip(torch.autograd.grad(terms["multiview_geometry"], (a, b)),
                              torch.autograd.grad(expected, (a, b))):
        torch.testing.assert_close(actual, target)


def test_empty_geometry_and_missing_neighbor():
    a = torch.tensor(0., dtype=torch.float64, requires_grad=True)
    pipe, source, result = pair(a, a)
    assert multiview_losses(pipe, source, result, 7000) == {}
    pipe.data.train_indices = [0]
    pipe.data._surface_neighbors.clear()
    pipe.render = lambda cam: pytest.fail("rendered without a neighbor")
    assert multiview_losses(pipe, source, result, 7000) == {}


def test_patch_inverse_contrast_constant_gate_and_homography_vjp():
    src, tgt = camera(0.), camera(.2)
    pixels = torch.tensor([[4.5, 4.5]], dtype=torch.float64)
    values = torch.arange(81, dtype=pixels.dtype).reshape(9, 9, 1)
    image = (values * .7).sin()
    normal = pixels.new_tensor([[0., 0., -1.]])
    distance = pixels.new_tensor([-2.])
    identity = torch.eye(4, dtype=pixels.dtype)
    inv = _patch_errors(image, -image, pixels, normal, distance, src, src, identity, 1)
    patch = image[3:6, 3:6]
    variance = (patch - patch.mean()).square().sum()
    torch.testing.assert_close(inv[0], 1 - variance.square() / (variance.square() + 1e-8))
    flat = _patch_errors(image, torch.ones_like(image), pixels, normal, distance, src, src, identity, 1)
    torch.testing.assert_close(flat, torch.ones_like(flat))
    transform = tgt.world_to_camera @ src.camera_to_world
    normal.requires_grad_()
    distance.requires_grad_()
    assert torch.autograd.gradcheck(
        lambda n, d: _patch_errors(image, image, pixels, n, d, src, tgt, transform, 1),
        (normal, distance))


def test_full_photometric_depth_backward_and_occlusion():
    a, b = [torch.tensor(z, dtype=torch.float64, requires_grad=True) for z in (2., 2.2)]
    pipe, source, result = pair(a, b)
    cost = multiview_losses(pipe, source, result, 7000)["multiview_photometric"]
    grad_a, grad_b = torch.autograd.grad(cost, (a, b), allow_unused=True)
    assert torch.isfinite(grad_a) and grad_a.abs() > 1e-8
    assert grad_b is None  # Neighbor depth only contributes detached visibility here.
    pipe.config.loss.multiview_pixel_threshold = .01
    assert multiview_losses(pipe, source, result, 7000) == {}


def test_studio_training_step_with_multiview_active(tmp_path):
    from splatforge.studio.demo import make_demo
    from splatforge.studio.step import StepContext, training_step

    cfg = QGS.default_config()
    cfg.data.source = str(make_demo(tmp_path / "scene", width=16, height=14, points=24, views=3))
    cfg.train.device = "cpu"
    cfg.densify.enabled = False
    cfg.model.opacity = .65
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        pipe = QGS.make_pipeline(cfg)
        optimizer = torch.optim.Adam(pipe.parameter_groups(), eps=1e-15)
        before = pipe.model.means.detach().clone()
        completed = training_step(StepContext(pipe, optimizer, 7000,
                                              lambda: pipe.data.sample(0), None, lambda: None))
    assert {"multiview_geometry", "multiview_photometric"} <= completed.terms.keys()
    assert all(torch.isfinite(value) for value in completed.terms.values())
    assert torch.any(before != pipe.model.means)
