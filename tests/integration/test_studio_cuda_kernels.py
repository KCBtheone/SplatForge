import pytest
import torch
import torch.nn.functional as F

from splatforge.studio.methods.gsdf_field import ProgressiveGrid
from splatforge.studio.native_kernels import (
    bound_centers,
    grid_sample,
    grid_sample_torch,
    pixel_composite,
    surface_composite,
)


def _compare_vjp(actual, expected, inputs, *, atol, rtol, retain_graph=False):
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=atol, rtol=rtol)
    probe = tuple(
        torch.cos(
            0.1 + torch.arange(a.numel(), device=a.device, dtype=a.dtype)
        ).reshape_as(a)
        for a in expected
    )
    a = torch.autograd.grad(actual, inputs, probe, retain_graph=retain_graph)
    b = torch.autograd.grad(expected, inputs, probe, retain_graph=retain_graph)
    for got, want in zip(a, b):
        torch.testing.assert_close(got, want, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_surface_composite_vjp_and_cutoff(dtype, studio_cuda_launches):
    with torch.cuda.stream(torch.cuda.Stream()):
        alpha = torch.tensor(
            [
                [0.05, 0.1, 0.2, 0.0, 0.1, 0.3],
                [0.99, 0.99, 0.99, 0.1, 0.99, 0.04],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
            ],
            dtype=dtype,
            device="cuda",
            requires_grad=True,
        )
        depth = (
            1.0 + torch.arange(24, dtype=dtype, device="cuda").reshape_as(alpha) / 12
        ).requires_grad_()
        colors = (
            torch.linspace(0.0, 1.0, 72, dtype=dtype, device="cuda")
            .reshape(4, 6, 3)
            .requires_grad_()
        )
        normals = torch.sin(5 * colors.detach()).requires_grad_()
        background = torch.tensor(
            [0.1, 0.2, 0.3], dtype=dtype, device="cuda", requires_grad=True
        )
        a = torch.where((1 - alpha).cumprod(-1) >= 1e-4, alpha, 0.0)
        remain = (1 - a).cumprod(-1)
        weight = F.pad(remain[:, :-1], (1, 0), value=1.0) * a
        mass = weight.sum(-1, keepdim=True)
        rgb = (weight[..., None] * colors).sum(1) + remain[:, -1:] * background
        nsum = (weight[..., None] * normals).sum(1)
        expected_depth = (weight * depth).sum(-1, keepdim=True) / mass.clamp_min(1e-8)
        inputs = (alpha, depth, colors, normals, background)
        actual = surface_composite(*inputs)
        tol = 3e-6 if dtype == torch.float32 else 2e-12
        _compare_vjp(
            actual,
            (a, remain, weight, rgb, nsum, mass, expected_depth),
            inputs,
            atol=tol,
            rtol=tol,
        )
    assert {"surface_forward", "surface_backward"} <= studio_cuda_launches


def test_qgs_saddle_footprint_and_camera_adjoint(studio_cuda_launches):
    from splatforge.studio.cameras import Camera
    from splatforge.studio.methods import methods
    from splatforge.studio.methods.surface_rays import SurfaceRayRenderer
    from splatforge.studio.renderers import GaussianView

    def cuda(values, *, grad=False):
        return torch.tensor(values, dtype=torch.float32, device="cuda", requires_grad=grad)

    means = cuda([[-0.2094254494, 0.1637970507, 1.5853238106]], grad=True)
    axes = cuda([[-0.2020118535, 0.1129076257, 0.0216354877]], grad=True)
    quats = cuda([[1.3351147175, -0.0588012077, 0.0250223577, -0.1348670721]], grad=True)
    scene = GaussianView(means, quats, axes.abs(), cuda([0.8077471852]), cuda([[[0., 0., 0.]]]), 0)
    scene.signed_scales = axes
    camera = Camera(cuda([[144., 0., -11.], [0., 144., -23.], [0., 0., 1.]]),
                    torch.eye(4, device="cuda"), 5, 5)
    config = methods.get("qgs").default_config().render
    config.native_cuda = True
    maps = SurfaceRayRenderer(config, mode="qgs").render(scene, camera)
    alpha = maps.alpha[2, 2, 0]
    # Measured at this single ray with the authors' CUDA rasterizer.
    assert alpha.item() == pytest.approx(0.05762693, abs=2e-6)
    assert maps.depth[2, 2, 0].item() == pytest.approx(1.55956340, abs=2e-6)
    grad_mean, grad_axes, grad_rot = torch.autograd.grad(alpha, (means, axes, quats))
    expected = (
        cuda([[209.07797, -637.58716, 93.30499]]),
        cuda([[-506.05090, -902.75146, 0.08156]]),
        cuda([[-36.71739, 3.91313, -41.64396, -372.91562]]),
    )
    for actual, target in zip((grad_mean, grad_axes, grad_rot), expected):
        torch.testing.assert_close(actual, target, rtol=5e-3, atol=0.05)
    assert {"quadric_footprint_forward", "quadric_footprint_backward"} <= studio_cuda_launches


def test_gggs_blends_by_center_distance_and_solves_radial_depth(studio_cuda_launches):
    from splatforge.studio.cameras import Camera
    from splatforge.studio.methods import methods
    from splatforge.studio.methods.surface_rays import SurfaceRayRenderer
    from splatforge.studio.renderers import GaussianView

    means = torch.tensor([[0.45, 0., 2.], [0.4, 0., 2.006]], device="cuda", requires_grad=True)
    size = torch.full_like(means, 0.25, requires_grad=True)
    colors = means.new_tensor([[[1., 0., 0.]], [[0., 0., 1.]]])
    scene = GaussianView(means, means.new_tensor([[1., 0., 0., 0.]]).expand(2, 4),
                         size, means.new_full((2,), 0.8), (colors - 0.5) / 0.28209479177387814, 0)
    camera = Camera(means.new_tensor([[34., 0., 18.5], [0., 35., 14.5], [0., 0., 1.]]),
                    torch.eye(4, device="cuda"), 37, 29)
    config = methods.get("gggs").default_config().render
    config.native_cuda = True
    maps = SurfaceRayRenderer(config, mode="gggs").render(scene, camera)
    center_rgb = maps.rgb[14, 25]
    assert center_rgb[2] > 3 * center_rgb[0]
    depth = maps.depth[14, 25, 0]
    assert 1.7 < depth.item() < 2.2
    gradients = torch.autograd.grad(depth, (means, size))
    assert all(gradient.isfinite().all() and gradient.abs().sum() > 0 for gradient in gradients)
    assert "stochastic_median_forward" in studio_cuda_launches


def test_pixel_composite_vjp_includes_empty_pixels(studio_cuda_launches):
    pixel = torch.tensor([0, 0, 0, 2, 2, 5], device="cuda")
    alpha = torch.tensor(
        [0.12, 0.999, 0.6, 0.2, 0.4, 0.5],
        device="cuda",
        dtype=torch.float64,
        requires_grad=True,
    )
    depth = torch.as_tensor(
        [1.0, 1.2, 2.0, 2.1, 2.6, 3.0], device="cuda", dtype=alpha.dtype
    ).requires_grad_()
    colors = (
        torch.linspace(0.2, 1.0, 18, device="cuda", dtype=alpha.dtype)
        .reshape(-1, 3)
        .requires_grad_()
    )
    maps = []
    for index in range(7):
        selected = pixel == index
        a = alpha[selected]
        remain = F.pad((1 - a).cumprod(0), (1, 0), value=1)[:-1]
        weight = remain * a
        maps.append(
            torch.cat(
                (
                    (weight[:, None] * colors[selected]).sum(0),
                    weight.sum()[None],
                    (weight * depth[selected]).sum()[None],
                )
            )
        )
    actual = pixel_composite(pixel, alpha, colors, depth, 7)
    _compare_vjp(
        actual,
        torch.stack(maps).split((3, 1, 1), dim=1),
        (alpha, colors, depth),
        atol=1e-11,
        rtol=1e-11,
    )
    assert {"pixel_forward", "pixel_backward"} <= studio_cuda_launches


def test_barycentric_vjp_accumulates_shared_vertices(studio_cuda_launches):
    vertices = (
        torch.arange(15, device="cuda", dtype=torch.float64).reshape(-1, 3) / 8
    ).requires_grad_()
    faces = torch.tensor([[0, 1, 2], [0, 2, 3], [1, 2, 4]], device="cuda")
    weights = vertices.new_tensor([[0.2, 0.1, 0.7], [0.25, 0.25, 0.5]]).requires_grad_()
    reference = (weights @ vertices[faces]).reshape(-1, 3)
    _compare_vjp(
        (bound_centers(vertices, faces, weights),),
        (reference,),
        (vertices, weights),
        atol=1e-12,
        rtol=1e-12,
    )
    assert {"bound_forward", "bound_backward"} <= studio_cuda_launches


@pytest.mark.parametrize("resolution", [0, 4], ids=["hashed", "dense"])
def test_gsdf_grid_first_and_second_derivatives(resolution, studio_cuda_launches):
    points = torch.tensor(
        [[0.02, 0.17, 0.31], [-0.3, 0.26, 0.35], [0.02, 0.17, 0.31]],
        dtype=torch.float64,
        device="cuda",
        requires_grad=True,
    )
    table = torch.sin(
        torch.arange((64 if resolution else 17) * 4, device="cuda", dtype=points.dtype)
    )
    table = table.reshape(-1, 4).requires_grad_()
    corners = ProgressiveGrid("dtu", 4).corners.cuda()

    actual = grid_sample(points, table, 3.4, resolution)
    expected = grid_sample_torch(points, table, corners, 3.4, resolution)
    _compare_vjp(
        (actual,),
        (expected,),
        (points, table),
        atol=2e-11,
        rtol=2e-11,
        retain_graph=True,
    )

    second_derivatives = []
    for values in (actual, expected):
        grad_x, grad_table = torch.autograd.grad(
            values.square().sum(), (points, table), create_graph=True
        )
        second_derivatives.append(
            torch.autograd.grad(
                grad_x.square().sum() + grad_table.square().sum(), (points, table)
            )
        )
    for a, b in zip(*second_derivatives):
        torch.testing.assert_close(a, b, atol=2e-10, rtol=2e-10)
    assert {
        "grid_forward",
        "grid_backward",
        "grid_double_backward",
    } <= studio_cuda_launches
