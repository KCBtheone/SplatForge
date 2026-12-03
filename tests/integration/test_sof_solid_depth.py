import math

import pytest
import torch

from splatforge.studio.methods.surface_rays import _author_solid_maps, sorted_solid_depth
from splatforge.studio.native_kernels import solid_blend_order


@pytest.mark.parametrize(("opacities", "selected", "offset"), [
    ([.8, .4], 0, math.sqrt(-2 * math.log(.5 / .8) / 4)),
    ([.25, .5], 1, math.sqrt(-2 * math.log((1 - .5 / .75) / .5) / 9)),
    ([.2, .2], 1, 0.),
    ([.5, .8], 0, 0.),
])
def test_sof_depth_adjoint_selects_one_peak(opacities, selected, offset):
    peak = torch.tensor([[2., 3.]], dtype=torch.float64, requires_grad=True)
    alpha = peak.new_tensor([opacities], requires_grad=True)
    precision = peak.new_tensor([[4., 9.]], requires_grad=True)
    before = torch.cat((torch.ones_like(alpha[:, :1]), 1 - alpha[:, :1]), dim=-1)
    depth, _ = sorted_solid_depth(peak, precision, alpha, before, peak[:, selected:selected + 1],
                                  peak_adjoint=True)
    torch.testing.assert_close(depth, peak[:, selected:selected + 1] - offset)
    grad, grad_precision, grad_alpha = torch.autograd.grad(depth.sum(), (peak, precision, alpha),
                                                          allow_unused=True)
    expected = torch.zeros_like(peak)
    expected[:, selected] = 1.
    torch.testing.assert_close(grad, expected)
    assert grad_precision is None and grad_alpha is None


@pytest.mark.parametrize("first_alpha", [0.5, 0.8])
def test_sof_cuda_solid_depth_and_opacity(first_alpha, studio_cuda_launches):
    peak = torch.tensor([[2.0, 3.0, 3.5]], device="cuda", requires_grad=True)
    precision = peak.new_tensor([[4.0, 9.0, 1.0]])
    opacity = peak.new_tensor([[first_alpha, 0.4, 0.8]], requires_grad=True)
    alpha = opacity * peak.new_tensor([[1.0, 1.0, 0.0]])
    before = torch.cat((torch.ones_like(alpha[:, :1]), (1 - alpha[:, :-1]).cumprod(-1)), -1)
    index = torch.zeros((1, 1), dtype=torch.long, device=peak.device)
    depth, occupancy, extent = _author_solid_maps(
        peak, precision, -2 * precision * peak, precision * peak.square(),
        opacity, alpha, before, index, peak[:, :1], 0.2, native_cuda=True,
    )
    crossing = 2.0 - math.sqrt(-2 * math.log(0.5 / first_alpha) / 4)
    second = 0.4 * math.exp(-0.5 * 9 * (crossing - 3.0) ** 2)
    torch.testing.assert_close(depth, peak.new_tensor([[crossing]]))
    torch.testing.assert_close(occupancy, peak.new_tensor([[0.5 + 0.5 * second]]))
    (depth_grad,) = torch.autograd.grad(depth.sum(), peak, retain_graph=True)
    torch.testing.assert_close(depth_grad, peak.new_tensor([[1, 0, 0]]))
    (opacity_grad,) = torch.autograd.grad(occupancy.sum(), opacity)
    expected_grad = [
        -second * (0.5 / first_alpha),
        (0.5 - second) / (1 - second)
        * math.exp(-0.5 * 9 * (crossing - 3.0) ** 2),
        0.0,
    ]
    torch.testing.assert_close(opacity_grad, peak.new_tensor([expected_grad]), atol=1e-6, rtol=1e-6)
    assert extent.isfinite().all()
    assert "solid_field_forward" in studio_cuda_launches


def test_sof_cuda_pixel_queue_emits_before_admitting_a_later_peak(studio_cuda_launches):
    depth = torch.tensor([[2, 3, 4, 5, 0.2, 1]], dtype=torch.float32, device="cuda")
    arrival = torch.arange(6, device=depth.device)
    priority = arrival.to(depth)
    order = solid_blend_order(depth, torch.ones_like(depth), arrival,
                              priority.expand(16, -1), priority.expand(64, -1), 1, 0)
    torch.testing.assert_close(order, arrival.new_tensor([[0, 4, 5, 1, 2, 3]]))
    assert "solid_blend_order" in studio_cuda_launches
