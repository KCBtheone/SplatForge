from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from splatforge.integrations.gsplat_radegs_moments import GsplatRadeMomentRenderer
from splatforge.integrations.radegs_filter3d import FilteredRenderer
from splatforge.studio.cameras import Camera
from splatforge.studio.methods.radegs import RaDeGS
from splatforge.studio.pipeline import GaussianPipeline
from splatforge.studio.renderers import RenderOutput


def test_actual_backend_rejected_before_render_or_update():
    pipeline = GaussianPipeline.__new__(GaussianPipeline)
    pipeline.method = RaDeGS(RaDeGS.default_config())
    pipeline.renderer = SimpleNamespace(render=Mock())
    with pytest.raises(RuntimeError, match="renderer.*raw normal_numerator"):
        pipeline.training_loss({}, 0)
    pipeline.renderer.render.assert_not_called()


def test_supported_wrapped_backend_allows_rgb_only_photo():
    pipeline = GaussianPipeline.__new__(GaussianPipeline)
    config = RaDeGS.default_config()
    pipeline.config = config
    pipeline.method = RaDeGS(config)
    pipeline.method.losses = Mock(
        side_effect=lambda pipeline, sample, output, step: {"photo": output.rgb.mean()}
    )
    pipeline.ops = object()
    pipeline.model = SimpleNamespace(appearance=None)
    camera = Camera(torch.eye(3), torch.eye(4), width=1, height=1)
    scene = SimpleNamespace(means=torch.zeros(1, 3))
    zero = torch.zeros(1, 1, 1)
    output = RenderOutput(
        rgb=torch.ones(1, 1, 3, requires_grad=True),
        alpha=zero,
        depth=zero,
        normals=zero.expand(-1, -1, 3),
        distortion_l1=None,
        distortion_l2=zero,
        median_depth=zero,
        ray_color=zero,
        ambiguity_mask=zero,
        distortion_profile="none",
    )
    backend = GsplatRadeMomentRenderer.__new__(GsplatRadeMomentRenderer)
    backend.render_rgb = Mock(return_value=output)
    state = SimpleNamespace(
        counts={"filter3d_render": 0}, apply=lambda scene, track: scene
    )
    pipeline.renderer = FilteredRenderer(backend, state)
    with (
        patch("splatforge.studio.pipeline.GaussianView.from_model", return_value=scene),
        patch("splatforge.studio.pipeline.multiview_losses", return_value={}),
    ):
        loss, _, actual = pipeline.training_loss({"camera": camera}, 0)
    assert actual is output
    assert actual.camera is camera
    assert actual.gaussian_rows is scene.means
    torch.testing.assert_close(loss, torch.tensor(1.0))
    loss.backward()
    torch.testing.assert_close(output.rgb.grad, torch.full_like(output.rgb, 1.0 / 3.0))
    backend.render_rgb.assert_called_once_with(scene, camera, selected=None)


def test_geometry_requires_actual_numerator_and_preserves_weighted_gradient():
    config = RaDeGS.default_config()
    method = RaDeGS(config)
    normal = torch.tensor([[[0.0, 0.0, 1.0]]])
    pipeline = SimpleNamespace(
        ops=lambda *args: (normal, torch.ones((1, 1), dtype=torch.bool))
    )
    sample = {"camera": SimpleNamespace(K=torch.eye(3)), "mask": torch.ones(1, 1, 1)}
    output = SimpleNamespace(
        distortion_l2=torch.zeros(1),
        depth=torch.ones(1, 1, 1),
        alpha=torch.tensor([[[0.8]]]),
        normals=normal,
        normal_numerator=None,
    )
    step = config.loss.geometric_start
    with pytest.raises(RuntimeError, match="geometry.*raw normal_numerator"):
        method.regularization(pipeline, sample, output, step)
    # Opposing contributions partially cancel; their unnormalized sum is 0.2.
    weights = torch.tensor([0.5, 0.3], requires_grad=True)
    directions = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    output.normal_numerator = (weights[:, None] * directions).sum(0).reshape(1, 1, 3)
    loss = method.regularization(pipeline, sample, output, step)["normal_consistency"]
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(0.6 * config.loss.normal))
    torch.testing.assert_close(
        weights.grad, torch.tensor([-1.0, 1.0]) * config.loss.normal
    )
