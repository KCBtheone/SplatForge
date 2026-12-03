from types import SimpleNamespace

import pytest
import torch

from splatforge.integrations.radegs_filter3d import convolve_fields
from splatforge.studio.cameras import Camera
from splatforge.studio.demo import make_demo
from splatforge.studio.methods.stochastic_filter import training_sigma
from splatforge.studio.methods.surface_splats import GGGS, SOF


def test_filter_camera_profiles_and_unseen_centers():
    K = torch.diag(torch.tensor([10., 10., 1.]))
    c = Camera(K, torch.eye(4), 10, 10)
    second = Camera(torch.diag(torch.tensor([20., 20., 1.])), torch.eye(4), 10, 10)
    xyz = torch.tensor([[0., 0., 2.], [.61, 0., 1.], [0., 0., .1], [0., 0., 4.]])
    unit = .2**.5
    # The point at x=.61 belongs to SOF's 15% padded raster and exceeds GGGS's 7.5%.
    torch.testing.assert_close(training_sigma(xyz, [c, second], "sof"), torch.tensor([2.,1.,4.,4.])*unit/10)
    torch.testing.assert_close(training_sigma(xyz, [c, second], "gggs"), torch.tensor([2.,4.,4.,4.])*unit/20)
    torch.testing.assert_close(training_sigma(xyz[2:3], [c], "sof"), torch.ones(1))
    torch.testing.assert_close(training_sigma(xyz[2:3], [c], "gggs"), torch.zeros(1))


@pytest.mark.parametrize("method", [SOF, GGGS])
def test_population_refresh_checkpoint_and_gaussian_export(tmp_path, method):
    cfg = method.default_config()
    cfg.data.source = str(make_demo(tmp_path / "input", width=15, height=15, points=20, views=3))
    cfg.train.device = "cpu"
    cfg.densify.start, cfg.densify.interval = 1, 1
    cfg.densify.gradient_threshold = 1000
    p = method.make_pipeline(cfg)
    optimizer = torch.optim.Adam(p.parameter_groups())
    old = p.filter_sigma.clone()
    with torch.no_grad():
        p.model.means[:, 2].add_(.4)
    p.after_step(2, optimizer)
    assert len(p.filter_sigma) == p.model.count and not torch.allclose(old, p.filter_sigma)
    saved = p.state_dict()
    with torch.no_grad():
        p.model.means[:, 2].sub_(.15)
    restored = method.make_pipeline(cfg)
    restored.load_state_dict(saved)
    torch.testing.assert_close(restored.filter_sigma, p.filter_sigma)
    assert not torch.allclose(training_sigma(restored.model.means, restored.filter_cameras, method.name), restored.filter_sigma)
    smoothed, opacity = convolve_fields(restored.model.scales, restored.model.opacities, restored.filter_sigma)
    fields = restored.gaussian_view()
    torch.testing.assert_close(fields.scales, smoothed)
    torch.testing.assert_close(fields.opacities, opacity)
    exported = restored.save_representation(tmp_path / "export")
    assert exported["filter3d_baked"]
    from plyfile import PlyData
    rows = PlyData.read(exported["path"])["vertex"].data
    for i in range(3):
        torch.testing.assert_close(torch.tensor(rows[f"scale_{i}"].copy()).exp(), smoothed[:,i])
    torch.testing.assert_close(torch.tensor(rows["opacity"].copy()).sigmoid(), opacity)


def test_gggs_training_step_with_continuous_geometry_and_patch(tmp_path):
    from splatforge.studio.step import StepContext, training_step
    cfg = GGGS.default_config()
    cfg.data.source = str(make_demo(tmp_path / "input", width=23, height=22, points=36, views=3))
    cfg.train.device = "cpu"
    cfg.model.opacity = .92
    cfg.densify.enabled = False
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(23)
        p = GGGS.make_pipeline(cfg)
        opt = torch.optim.Adam(p.parameter_groups())
        result = training_step(StepContext(p, opt, 6999, lambda:p.data.sample(0),None,lambda:None))
    assert {"multiview_geometry","multiview_photometric","surface_normal_consistency"} <= result.terms.keys()
    assert all(torch.isfinite(v) for v in result.terms.values())


@pytest.mark.parametrize("method", [SOF, GGGS])
def test_reset_caps_filtered_opacity_and_preserves_adam_step(tmp_path, method):
    cfg = method.default_config()
    cfg.data.source = str(make_demo(tmp_path / "input",width=15,height=15,points=20,views=3))
    cfg.train.device = "cpu"
    cfg.densify.reset_opacity_every = 3
    p = method.make_pipeline(cfg)
    opt = torch.optim.Adam(p.parameter_groups())
    par = p.model.params["opacity_logits"]
    par.sum().backward()
    opt.step()
    with torch.no_grad():
        par.copy_(torch.linspace(-6.,6.,len(par)))
        p.filter_sigma.copy_(torch.linspace(.05,2.,len(par)))
    before = p.gaussian_view().opacities.detach().clone()
    raw_before = par.sigmoid().detach().clone()
    p.after_step(3,opt)
    torch.testing.assert_close(p.gaussian_view().opacities,before.clamp_max(.01))
    keep = before < .01
    assert keep.any() and (~keep).any()
    torch.testing.assert_close(par.sigmoid()[keep],raw_before[keep])
    assert opt.state[par]["step"] == 1
    assert not opt.state[par]["exp_avg"].any() and not opt.state[par]["exp_avg_sq"].any()
