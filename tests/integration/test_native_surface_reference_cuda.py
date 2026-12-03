"""Direct paired CUDA renders; select the installed author extension with SPLATFORGE_REFERENCE_METHOD."""

import importlib
import os

import pytest
import torch
import torch.nn.functional as F

from splatforge.studio.cameras import Camera
from splatforge.studio.methods import methods
from splatforge.studio.methods.surface_rays import SurfaceRayRenderer
from splatforge.studio.renderers import GaussianView, TorchRenderer


@pytest.mark.parametrize("count", [1, 2])
def test_author_cuda_and_native_on_same_geometry(count):
    _paired_raster(count)


@pytest.mark.parametrize("case", ["optical_axis", "saddle", "close_clip", "far_clip", "behind", "deep_overlap", "saturated"])
def test_qgs_ray_geometry(case):
    if os.environ.get("SPLATFORGE_REFERENCE_METHOD") != "qgs":
        pytest.skip("Requires the author QGS CUDA reference")
    _paired_raster(12 if case == "deep_overlap" else 1, case=case)


@pytest.mark.parametrize("case", ["far_clip", "saturated", "minified", "deep_overlap"])
def test_disk_ray_geometry(case):
    if os.environ.get("SPLATFORGE_REFERENCE_METHOD") != "2dgs":
        pytest.skip("Requires the author 2DGS CUDA reference")
    _paired_raster(12 if case == "deep_overlap" else 1, case=case)


def _paired_raster(count, *, case=None):
    mode = os.environ.get("SPLATFORGE_REFERENCE_METHOD")
    if mode is None:
        pytest.skip("Set SPLATFORGE_REFERENCE_METHOD with its CUDA extension installed")
    extensions = {
        "2dgs": "diff_surfel_rasterization",
        "qgs": "diff_quadratic_rasterization",
        "gggs": "diff_gaussian_rasterization",
        "sof": "diff_gaussian_rasterization",
        "gof": "diff_gaussian_rasterization",
    }
    ext = importlib.import_module(extensions[mode])

    def tensor(value):
        return torch.tensor(value, device="cuda", dtype=torch.float32)

    h, w, fx, fy = 29, 37, 34.0, 35.0
    camera = Camera(
        tensor([[fx, 0, w / 2], [0, fy, h / 2], [0, 0, 1]]),
        torch.eye(4, device="cuda"),
        w,
        h,
    )
    projection = tensor(
        [
            [fx / (w / 2), 0, 0, 0],
            [0, fy / (h / 2), 0, 0],
            [0, 0, 100 / 99.99, -1 / 99.99],
            [0, 0, 1, 0],
        ]
    ).T.contiguous()
    settings = dict(
        image_height=h,
        image_width=w,
        tanfovx=w / (2 * fx),
        tanfovy=h / (2 * fy),
        bg=tensor([0, 0, 0]),
        scale_modifier=1.0,
        viewmatrix=camera.world_to_camera,
        projmatrix=projection,
        sh_degree=0,
        campos=camera.origin,
        prefiltered=False,
        debug=False,
    )
    extra = {}
    if mode == "qgs":
        settings.update(
            kernel_size=-1.0,
            subpixel_offset=torch.zeros((h, w, 2), device="cuda"),
            sigma=3.0,
            cam_intr=torch.tensor([fx, fy, w / 2, h / 2]),
            stop_z_gradient=False,
            reciprocal_z=False,
            return_depth=True,
            return_normal=True,
        )
    elif mode == "sof":
        sort = ext.ExtendedSettings()
        sort.sort_settings.sort_mode = ext.SortMode(3)
        sort.sort_settings.sort_order = ext.GlobalSortOrder(3)
        sort.load_balancing = True
        sort.culling_settings.rect_bounding = True
        sort.culling_settings.tight_opacity_bounding = True
        settings.update(
            settings=sort,
            inv_viewprojmatrix=projection.inverse().contiguous(),
            debug_data=ext.DebugVisualization(),
        )
    elif mode == "gggs":
        settings.update(sg_degree=0, kernel_size=0.0, require_depth=True)
        extra = dict(
            sg_axis=torch.empty(count, 0, 3, device="cuda"),
            sg_sharpness=torch.empty(count, 0, 1, device="cuda"),
            sg_color=torch.empty(count, 0, 3, device="cuda"),
        )
    elif mode == "gof":
        settings.update(kernel_size=0.0, subpixel_offset=torch.zeros((h, w, 2), device="cuda"))

    def parameters():
        inputs = (
                [[0.14, -0.1, 2.2], [-0.04, 0.13, 2.45]],
                [[0.32, 0.46, 0.11], [0.27, 0.4, 0.14]],
                [[0.95, 0.14, -0.22, 0.03], [0.91, 0.25, 0.1, -0.17]],
                [0.83, 0.66],
                [[[0.45, 0.03, -0.1]], [[-0.23, 0.12, 0.34]]],
        )
        ids = torch.arange(count, device="cuda")
        values = [tensor(item)[ids % 2] for item in inputs]
        if case == "deep_overlap":
            values[0][:, 2] = 2.0 + 0.012 * ids
            values[3] *= 0.20
        return tuple(x.requires_grad_() for x in values)

    reference, native = parameters(), parameters()
    with torch.no_grad():
        for params in (reference, native):
            if case == "optical_axis":
                params[2].zero_()
                params[2][:, 0] = 1
            elif case == "minified":
                params[1][:, :2].mul_(.05)
            elif case == "saddle":
                params[1][:, 0].neg_()
            elif case == "saturated":
                params[3].fill_(0.9999)
            elif case in ("close_clip", "far_clip", "behind"):
                factor = {"close_clip": 0.05, "far_clip": 60, "behind": 0.008}[case]
                params[0].mul_(factor)
                params[1].mul_(factor)
    m, s, q, a, sh = reference
    ref_screen = torch.zeros_like(m, requires_grad=True)
    raster = ext.GaussianRasterizer(ext.GaussianRasterizationSettings(**settings))
    output = raster(
        means3D=m,
        means2D=ref_screen,
        scales=s[:, :2].contiguous() if mode == "2dgs" else s,
        rotations=F.normalize(q, dim=-1),
        opacities=a[:, None],
        shs=sh,
        **extra,
    )
    if mode in ("sof", "qgs", "gof"):
        packed = output[0]
        rgb, alpha, depth, normal = packed[:3], packed[7:8], packed[6:7], packed[3:6]
    elif mode == "gggs":
        rgb, _, depth, alpha, normal = output
    else:
        rgb, _, packed = output
        alpha, depth, normal = packed[1:2], packed[:1], packed[2:5]
    ref_rgb, ref_alpha, ref_depth, ref_normal = [
        x.reshape(-1, h, w).permute(1, 2, 0) for x in (rgb, alpha, depth, normal)
    ]
    m, s, q, a, sh = native
    view = GaussianView(m, q, s, a, sh, 0)
    view.signed_scales = s
    config = methods.get(mode).default_config().render
    if mode != "gof":
        config.native_cuda = True
    renderer_type = TorchRenderer if mode == "gof" else SurfaceRayRenderer
    result = renderer_type(config, mode=mode).render(view, camera)
    if mode == "qgs":
        torch.testing.assert_close(output[1].to(result.projected_radii), result.projected_radii)
    if case == "behind":
        assert ref_alpha.count_nonzero() == result.alpha.count_nonzero() == 0
        return
    observed = (ref_alpha[..., 0] > 0.05) & (result.alpha[..., 0] > 0.05)
    assert observed.any()
    assert torch.equal(ref_depth[..., 0] > 0, result.depth[..., 0] > 0)
    depth = result.depth * result.alpha if mode in ("2dgs", "qgs") else result.depth
    normal = result.normals if mode == "gggs" else result.normal_numerator
    # SOF's CUDA float quadratic roots are most sensitive near tangency.
    for a, b in [
        (ref_rgb, result.rgb),
        (ref_alpha, result.alpha),
        (ref_depth, depth),
        (ref_normal, normal),
    ]:
        torch.testing.assert_close(a, b, atol=8e-4, rtol=2e-4)
    weight = (
        torch.linspace(0.2, 1.1, h * w, device="cuda").reshape(h, w, 1)
        * observed[..., None]
    )
    if mode in ("gof", "sof"):
        reference_distortion = packed[8][..., None]
        torch.testing.assert_close(reference_distortion, result.distortion_l2, atol=2e-6, rtol=3e-3)
        official = torch.autograd.grad((reference_distortion * weight).sum(), reference[:4], retain_graph=True)
        computed = torch.autograd.grad((result.distortion_l2 * weight).sum(), native[:4], retain_graph=True, allow_unused=True)
        for target, current in zip(official, computed):
            torch.testing.assert_close(target, torch.zeros_like(target) if current is None else current, atol=2e-5, rtol=0.008)
    if mode == "gof":
        from splatforge.studio.losses import surface_depth_geometry

        ref_direction, _ = surface_depth_geometry(ref_depth[..., 0], camera.K)
        ref_consistency = (1 - (F.normalize(ref_normal, dim=-1) * ref_direction).sum(-1)).mean()
        recipe = methods.get(mode)(methods.get(mode).default_config())
        terms = recipe.regularization(None, {"camera": camera}, result, 14999)
        assert recipe.regularization(None, {"camera": camera}, result, 14998) == {}
        torch.testing.assert_close(terms["normal_consistency"], ref_consistency * 0.05)
        torch.testing.assert_close(terms["depth_distortion"], reference_distortion.mean() * 100, atol=2e-6, rtol=3e-3)
        ref_geometry = torch.autograd.grad(ref_consistency * 0.05, reference[:4], retain_graph=True)
        local_geometry = torch.autograd.grad(terms["normal_consistency"], native[:4], retain_graph=True)
        for target, current in zip(ref_geometry, local_geometry):
            torch.testing.assert_close(target, current, atol=4e-5, rtol=5e-3)
    if mode == "sof":
        # Keep opacity and depth separate: the SOF trainer supplies a
        # peak-depth surrogate VJP and evaluates opacity at a fixed depth.
        for name, expected, actual in (("depth", ref_depth, depth), ("opacity", ref_alpha, result.alpha)):
            first = torch.autograd.grad((expected * weight).sum(), reference, retain_graph=True)
            second = torch.autograd.grad((actual * weight).sum(), native, retain_graph=True,
                                         allow_unused=True)
            for label, x, y in zip(("means", "scale", "rotation", "opacity", "SH"), first, second):
                y = torch.zeros_like(x) if y is None else y
                torch.testing.assert_close(x, y, atol=.004, rtol=.004,
                                           msg=lambda message: f"SOF {name}/{label}: {message} {x} {y}")
    if mode in ("2dgs", "qgs"):
        if mode == "qgs":
            ref_dist, ref_median = [packed[i][..., None] for i in (8, 9)]
        else:
            ref_dist, ref_median = [packed[i][..., None] for i in (6, 5)]
        screen_grad = torch.autograd.grad((ref_rgb * weight).sum(), ref_screen, retain_graph=True)[0]
        native_screen_grad = torch.autograd.grad((result.rgb * weight).sum(), result.projected_means, retain_graph=True)[0]
        if mode == "2dgs":
            native_screen_grad = native_screen_grad * native_screen_grad.new_tensor([w / 2, h / 2])
        torch.testing.assert_close(screen_grad[:, :2], native_screen_grad, atol=4e-3, rtol=4e-3)
        torch.testing.assert_close(ref_median, result.median_depth, atol=8e-4, rtol=2e-4)
        torch.testing.assert_close(ref_dist, result.distortion_l2, atol=8e-7, rtol=5e-3)
        for name, channel, candidate in (
            ("alpha", ref_alpha, result.alpha),
            ("depth", ref_depth, depth),
            ("normal", ref_normal, normal),
            ("median", ref_median, result.median_depth),
            ("distortion", ref_dist, result.distortion_l2),
        ):
            upstream = torch.autograd.grad(
                (channel * weight).sum(), reference[:4], retain_graph=True
            )
            independent = torch.autograd.grad(
                (candidate * weight).sum(), native[:4], retain_graph=True,
                allow_unused=True,
            )
            for parameter, true, inferred in zip(("position", "scale", "rotation", "opacity"), upstream, independent):
                if inferred is None:
                    inferred = torch.zeros_like(true)
                torch.testing.assert_close(true, inferred, atol=4e-3, rtol=4e-3, msg=lambda e: f"{name}/{parameter} {e}")
    if mode in ("gof", "sof"):
        # Both kernels accumulate expanded quadratic coefficients with FP32 atomics.
        # Sum the same full-frame adjoint in strips so cancellation in a
        # many-pixel reduction cannot dominate the small thickness gradient.
        strip_grads = [
            torch.autograd.grad((ref_rgb[rows] * weight[rows]).sum(), reference, retain_graph=True)
            for rows in (slice(start, start + 3) for start in range(0, h, 3))
        ]
        ref_grad = [torch.stack(chunks).double().sum(0).float() for chunks in zip(*strip_grads)]
    else:
        ref_grad = torch.autograd.grad((ref_rgb * weight).sum(), reference)
    new_grad = torch.autograd.grad(
        (result.rgb * weight).sum(), native, retain_graph=True
    )
    for i, (g, hg) in enumerate(zip(ref_grad, new_grad)):
        torch.testing.assert_close(g, hg, atol=4e-3, rtol=4e-3, msg=lambda e: f"{mode} RGB parameter {i}: {e}")
