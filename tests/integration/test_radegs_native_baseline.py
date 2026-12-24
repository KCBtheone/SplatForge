"""Native baseline selection and its promotion boundary are explicit."""

from unittest.mock import Mock

from splatforge.integrations.gsplat_radegs_moments import GsplatRadeMomentRenderer
from splatforge.studio.config import RenderConfig
from splatforge.studio.methods.radegs import RaDeGS


def test_dtu_recipe_does_not_replace_studio_moments_default():
    config = RaDeGS.default_config()
    assert config.render.backend == "gsplat-radegs-moments"
    assert config.loss.geometric_start == 7000
    assert config.loss.depth_distortion == 0.0
    assert config.train.steps == 30000
    assert not config.loss.multiview and not config.model.appearance
    from splatforge.studio.config import load_config

    cfg = load_config(method="radegs", overrides=["render.backend=gsplat-radegs-dtu", "data.source=scene"])
    assert cfg.model.appearance and cfg.model.paper_sh_lr_split
    assert cfg.loss.multiview and cfg.loss.multiview_geometry == .02 and cfg.loss.multiview_photometric == .3
    assert cfg.densify.prune_opacity == .05 and cfg.render.eps2d == 0
    assert cfg.data.test_every == 0 and cfg.train.seed == 0


def test_dtu_sampling_blur_includes_overscan_and_handles_invisible_points():
    import torch
    from splatforge.studio.cameras import Camera
    from splatforge.studio.radegs_dtu import sampling_sigma

    camera = Camera(torch.tensor([[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]]),
                    torch.eye(4), 100, 100)
    points = torch.tensor([[0.55, 0., 1.], [0., 0., 2.], [0., 0., .15], [3., 0., 1.]])
    sigma = sampling_sigma(points, [camera])
    torch.testing.assert_close(sigma, torch.tensor([1., 2., 2., 2.]) * (.2**.5 / 100))


def test_ndc_absolute_channel_uses_axis_sum_and_visible_rows():
    import torch
    from types import SimpleNamespace
    from splatforge.studio.radegs_dtu import RaDeDensifier

    model = SimpleNamespace(device="cpu", count=2)
    tracker = RaDeDensifier(RaDeGS.default_config().densify, model)
    xy = torch.zeros((1, 2, 2), requires_grad=True)
    xy.grad = torch.tensor([[[.3, -.8], [100., 100.]]])
    xy.absgrad = torch.tensor([[[.5, 1.], [100., 100.]]])
    tracker.observe(SimpleNamespace(projected_means=xy, projected_radii=torch.tensor([3, 0]),
                                    rgb=torch.empty(10, 20, 3)), model)
    torch.testing.assert_close(tracker.gradient, torch.tensor([5., 0.]))
    torch.testing.assert_close(tracker.absolute, torch.tensor([10., 0.]))
    torch.testing.assert_close(tracker.observations, torch.tensor([1., 0.]))


def test_native_geometry_returns_upstream_outputs_without_stable_operator():
    from types import SimpleNamespace
    import torch

    renderer = GsplatRadeMomentRenderer.__new__(GsplatRadeMomentRenderer)
    renderer.config = RenderConfig()
    renderer.stable_geometry = False
    renderer.cuda_geometry = False
    renderer.ops = Mock(
        side_effect=AssertionError("native must not call self-developed geometry")
    )
    outputs = tuple(object() for _ in range(8))
    renderer.project = Mock(return_value=outputs)
    scene = SimpleNamespace(
        means=torch.zeros(1, 3),
        quats=torch.zeros(1, 4),
        scales=torch.ones(1, 3),
        opacities=torch.ones(1),
    )
    camera = SimpleNamespace(
        world_to_camera=torch.eye(4), K=torch.eye(3), width=8, height=8
    )
    assert renderer.geometry(scene, camera) is outputs
    assert renderer.project.call_args.kwargs["radegs"] is True
    renderer.ops.assert_not_called()
