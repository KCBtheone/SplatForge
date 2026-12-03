import math

import pytest
import torch

from splatforge.studio.methods.surface_rays import sorted_solid_depth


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
