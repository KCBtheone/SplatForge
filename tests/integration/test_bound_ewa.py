"""DTU SuGaR and GSDF scene, compositing, and joint SDF tests."""

import json
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import pytest
import torch

from splatforge.studio.methods import methods


def _bound_scene(tmp_path, cuda):
    (tmp_path/"images").mkdir()
    camera_dir = tmp_path/"vanilla"
    camera_dir.mkdir()
    cameras = []
    for i in range(2):
        Image.new("RGBA", (14, 12), (210, 80, 122, 128)).save(tmp_path/f"images/{i}.png")
        cameras.append(dict(img_name=str(i), width=14, height=12, fx=18., fy=19.,
                            rotation=np.eye(3).tolist(), position=[.1*i, 0., 0.]))
    (camera_dir/"cameras.json").write_text(json.dumps(cameras))
    attrs = [(k, "f4") for k in "xyz"]+[(k, "u1") for k in ("red", "green", "blue")]
    pts = np.array([(-.41,-.38,1.7,230,40,70), (.42,-.32,1.76,10,220,22),
                    (.32,.38,1.99,0,40,255), (-.27,.41,1.9,255,255,80)], dtype=attrs)
    faces = np.array([([0,1,2],), ([0,2,3],)], dtype=[("vertex_indices","i4",(3,))])
    path = tmp_path/"mesh.ply"
    PlyData([PlyElement.describe(pts, "vertex"), PlyElement.describe(faces, "face")]).write(str(path))
    cfg = methods.get("sugar").default_config()
    cfg.data.source = str(tmp_path)
    cfg.data.downscale = 1
    cfg.data.surface = str(path)
    cfg.data.checkpoint = str(camera_dir)
    cfg.data.sugar_dtu = True
    cfg.render.background = (0., 0., 0.)
    cfg.render.near = .2
    cfg.train.device = "cuda" if cuda else "cpu"
    cfg.train.output = str(tmp_path/"fit")
    if cuda:
        cfg.render.native_cuda = True
        cfg.render.backend = "bound-ewa"
    return methods.get("sugar").make_pipeline(cfg.validate())


def test_colored_surface_needs_only_checkpoint_cameras(tmp_path):
    p = _bound_scene(tmp_path, False)
    m = p.model
    assert len(p.data.train_indices)==2 and m.count==2 and m.angle.shape==(2, 2)
    torch.testing.assert_close(m.means, m.vertices[m.faces].mean(1))
    assert abs(p.vertex_lr_scale-.00055)<1.e-8
    torch.testing.assert_close(p.data.sample(0, "cpu")["image"][0, 0],
                               torch.tensor([210., 80., 122.])/255)
    opt = torch.optim.Adam(p.parameter_groups())
    p.update_learning_rates(999, opt)
    assert int(m.active_sh_degree)==0
    p.update_learning_rates(1000, opt)
    assert int(m.active_sh_degree)==1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bound EWA CUDA")
def test_bound_ewa_subpixel_derivatives():
    from splatforge.providers.torch.gaussian.bound_ewa import _Composite

    n, width, height = 6, 12, 9
    rows = torch.zeros(n, 16, device="cuda")
    t = torch.linspace(0., 1., n, device=rows.device)
    rows[:, 0], rows[:, 1] = 4+t*4, 6-t*3
    rows[:, 2], rows[:, 3], rows[:, 4] = .17+t*.18, -.07+t*.14, .31-t*.1
    rows[:, 5], rows[:, 7] = .18+.33*t, 1.7+t
    rows[:, 8:14] = torch.arange(n*6, device=rows.device).view(n, 6)/19.
    rows.requires_grad_()
    k = torch.eye(3, device=rows.device)
    offsets = torch.tensor([0, n], dtype=torch.int32, device=rows.device)
    ids = torch.arange(n, dtype=torch.int32, device=rows.device)
    out = _Composite.apply(rows, offsets, ids, k, width, height)
    x = rows[:, 0]-(torch.arange(width, device=rows.device)[:, None]+.5)
    y = rows[:, 1]-(torch.arange(height, device=rows.device)[:, None, None]+.5)
    energy = rows[:, 2]*x*x+2*rows[:, 3]*x*y+rows[:, 4]*y*y
    a = rows[:, 5]*(-.5*energy).exp()
    a = torch.where(a>=(1/255), a, 0.)
    before = torch.nn.functional.pad((1.-a).cumprod(-1)[:, :, :-1], (1,0), value=1.)
    weights = a*before
    color = weights @ rows[:, 8:11]
    normal = weights @ rows[:, 11:14]
    depth = weights @ rows[:, 7:8]
    second = weights @ rows[:, 7:8].square()
    ref = torch.cat((color, weights.sum(-1, keepdim=True), normal, depth, second), -1)
    torch.testing.assert_close(out[..., :9], ref, atol=1.e-5, rtol=1.e-5)
    adjoint = torch.linspace(-.3, .8, ref.numel(), device=rows.device).view_as(ref)
    dr, = torch.autograd.grad(ref, (rows,), adjoint)
    dg, = torch.autograd.grad(out[..., :9], (rows,), adjoint)
    torch.testing.assert_close(dr, dg, atol=1.e-4, rtol=2.e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bound EWA CUDA")
def test_sugar_dtu_all_parameters_train(tmp_path):
    p = _bound_scene(tmp_path, True)
    # Break circular symmetry so rotation has an observable derivative.
    with torch.no_grad():
        p.model.log_radii[:, 0].add_(.1)
    opt = torch.optim.Adam(p.parameter_groups())
    p.update_learning_rates(4500, opt)
    loss, terms, result = p.training_loss(p.data.sample(0, "cuda"), 4500)
    assert set(terms) == {"mesh_normal", "photometric"}
    assert result.depth.max() > 0 and torch.isfinite(loss)
    loss.backward()
    for name, value in p.model.named_parameters():
        assert value.grad.isfinite().all() and value.grad.abs().max() > 0, name


def test_gsdf_grid_requires_an_unused_dtu_field():
    from splatforge.studio.trainer import check_resume_configuration

    cfg = methods.get("gsdf").default_config()
    cfg.data.source = "scan24"
    cfg.train.gsdf_grid = "tinycudann"
    with pytest.raises(ValueError, match="tinycudann"):
        cfg.validate()
    cfg.data.downscale, cfg.data.test_every, cfg.data.gsdf_dtu = 1, 8, True
    cfg.model.geometry_profile = "dtu"
    cfg.render.backend, cfg.render.native_cuda = "bound-ewa", True
    cfg.train.gsdf_grid = "studio"
    saved = cfg.validate().to_dict()
    assert "gsdf_grid" not in saved["train"]
    cfg.train.gsdf_grid = "tinycudann"
    cfg.validate()
    payload = dict(step=cfg.train.gaussian_warmup, pipeline=dict(model=dict(joint_updates=0)),
                   optimizer=dict(state={0: {}}, param_groups=[dict(name="background", params=[1])]))
    check_resume_configuration(cfg, saved, checkpoint=payload)
    assert "gsdf_grid" not in saved["train"]
    for forbidden in (None, {**payload, "step": payload["step"] + 1},
                      {**payload, "pipeline": dict(model=dict(joint_updates=1))},
                      {**payload, "optimizer": {**payload["optimizer"], "state": {1: {}}}}):
        with pytest.raises(ValueError, match="resume configuration"):
            check_resume_configuration(cfg, saved, checkpoint=forbidden)
    cfg.train.scaffold_sampling = "author"
    with pytest.raises(ValueError, match="resume configuration"):
        check_resume_configuration(cfg, saved, checkpoint=payload)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gsdf_grid_tinycudann_gradients_and_layout():
    tcnn = pytest.importorskip("tinycudann")
    from splatforge.studio.methods.gsdf_field import ProgressiveGrid

    grid = ProgressiveGrid("dtu", 11, native_cuda=True, dtu_addressing=True).cuda()
    keys = tuple(grid.state_dict())
    grid.enable_tcnn()
    assert isinstance(grid.tcnn, tcnn.Encoding) and tuple(grid.state_dict()) == keys
    assert len(list(grid.parameters())) == 16
    x = torch.rand(16, 8, 3, device="cuda", requires_grad=True)
    full = grid(x, 0, background=True)
    y = grid(x, 9000)
    assert full.shape == (16, 8, 32) and y.shape == (16, 8, 35)
    torch.testing.assert_close(y[..., 3:15], full[..., :12])
    assert not y[..., 15:].any() and full[..., 12:].abs().max() > 0
    normals = torch.autograd.grad(y[..., 3:].sum(), x, create_graph=True)[0]
    (normals.norm(dim=-1).mean() + y[..., 3:].square().sum()).backward()
    assert x.grad.isfinite().all() and x.grad.abs().max() > 0
    for i, table in enumerate(grid.tables):
        assert table.grad.isfinite().all() and bool(table.grad.abs().max()) == (i < 6)


def test_scaffold_sampling_is_explicit_and_preserves_warmup_resume():
    import random
    from types import SimpleNamespace
    from splatforge.studio.methods.joint_sdf import JointScene, JointPipeline
    from splatforge.studio.trainer import Trainer, check_resume_configuration, random_state, restore_random_state

    cfg = methods.get("gsdf").default_config()
    cfg.data.source = "scan24"
    cfg.data.downscale, cfg.data.test_every = 1, 8
    cfg.model.geometry_profile, cfg.model.hash_log2_size = "dtu", 8
    cfg.render.backend, cfg.render.native_cuda = "bound-ewa", True
    cfg.data.gsdf_dtu = True
    original = cfg.validate().to_dict()
    assert "scaffold_sampling" not in original["train"]
    cfg.train.scaffold_sampling = "author"
    cfg.validate()
    with pytest.raises(ValueError, match="resume configuration"):
        check_resume_configuration(cfg, original)
    state = random_state()
    try:
        points = torch.tensor([[0., .1, .1], [.03, .01, .02]])
        p = object.__new__(JointPipeline)
        p.config, p.camera_extent = cfg, 1.
        p.model = JointScene(points, torch.zeros_like(points), cfg.model, 42, dtu=True)
        p.data = SimpleNamespace(train_indices=[i for i in range(49) if i % 8])
        t = object.__new__(Trainer)
        t.config, t.pipeline = cfg, p
        t.order, t.order_offset, t.step = [], 0, 0
        opt = torch.optim.Adam(p.parameter_groups())
        p.update_learning_rates(0, opt)
        choices, picks = list(p.data.train_indices), random.Random(0)
        for i in range(42):
            if i == 12:
                partial = random_state()
                random.randrange(200)
                restore_random_state(partial)
            assert t.sample_index() == choices.pop(picks.randrange(len(choices)))
            t.order_offset += 1
            t.step += 1
        with torch.no_grad():
            p.model.opacity_head[0].bias.fill_(.42)
        p.update_learning_rates(42, opt)
        torch.testing.assert_close(p.model.opacity_head[0].bias, torch.full((32,), .42))
        assert cfg.train.seed == 42
    finally:
        restore_random_state(state)


def test_dtu_grid_requires_author_frame_and_split():
    from splatforge.studio.methods.joint_sdf import JointScene

    cfg = methods.get("gsdf").default_config()
    cfg.data.source = "scan24"
    cfg.data.gsdf_dtu = True
    cfg.model.geometry_profile = "dtu"
    cfg.model.hash_log2_size = 8
    with pytest.raises(ValueError, match="holdout"):
        cfg.validate()
    cfg.data.downscale, cfg.data.test_every = 1, 8
    cfg.render.backend, cfg.render.native_cuda, cfg.train.device = "bound-ewa", True, "cuda"
    cfg.validate()
    points = torch.tensor([[.1,.1,-.3], [.12,.2,-.33], [.13,.41,.1]])
    scene = JointScene(points, torch.zeros_like(points), cfg.model, 42, dtu=True)
    assert torch.count_nonzero(scene.center) == 0 and float(scene.radius) == pytest.approx(.7)
    assert scene.encoding.start_level == 4
    grid = scene.encoding
    assert grid.resolutions[5] == 129 and grid.level_count(9000) == 6
    assert grid.restore_layout(None, 9000)[5].item() == 129
    layout = grid.lattice_sizes.clone()
    assert grid.restore_layout(None, 9001)[5].item() == 128
    assert grid.restore_layout(layout, 30000)[5].item() == 129
    assert scene.encoding.channels == 2 and scene.offsets_per_anchor == 10
    assert len(scene.parameter_groups(cfg.train)) > 4


def test_scaffold_drops_singular_projected_covariance():
    from splatforge.providers.torch.gaussian.bound_ewa import _footprint

    xyz = torch.tensor([[0., 0., 1.], [0., 0., 1.]])
    frame = torch.tensor([[[10000., .01, 0.], [10000., -.01, 0.], [0., 0., .01]],
                          [[1., 0., 0.], [0., .5, 0.], [0., 0., .2]]], requires_grad=True)
    k = torch.tensor([[1., 0., 8.], [0., 1., 8.], [0., 0., 1.]])
    _, conic, _, _, _, active = _footprint(xyz, frame, k, 16, 16, .3, .2, scaffold=True)
    assert active.tolist() == [False, True]
    assert conic.isfinite().all()
    torch.testing.assert_close(conic[1], torch.tensor([1/1.3, 0., 1/.55]))
    conic[active].sum().backward()
    assert not frame.grad[0].any() and frame.grad[1].abs().max() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="scaffold EWA CUDA")
def test_scaffold_depth_normal_and_screen_derivative():
    from types import SimpleNamespace
    from splatforge.studio.renderers import GaussianView
    from splatforge.providers.torch.gaussian.bound_ewa import BoundEWA

    def array(data):
        return torch.tensor(data, device="cuda", dtype=torch.float32)
    cfg = methods.get("gsdf").default_config()
    renderer = BoundEWA(cfg.render, mode="scaffold")
    camera = SimpleNamespace(origin=array([0,0,0]), world_to_camera=torch.eye(4, device="cuda"),
                             width=13, height=9, K=array([[12,0,6.5],[0,12,4.5],[0,0,1]]))
    xyz = array([[.25,0,1.5]]).requires_grad_()
    scene = GaussianView(xyz, array([[1,0,0,0]]), array([[.03,.16,.17]]),
                         array([.7]), array([[[0,0,0]]]), 0)
    out = renderer.render(scene, camera)
    assert out.alpha[4,8].item() == pytest.approx(.7)
    assert out.radial_numerator[4,8].item() == pytest.approx(.7 * xyz.norm().item())
    assert out.depth[4,8].item() == pytest.approx(1.5)
    torch.testing.assert_close(out.normals[4,8], array([-1,0,0]))
    out.radial_numerator[4,7].backward()
    assert xyz.grad.isfinite().all() and out.projected_means.grad.norm() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA SSIM")
def test_scaffold_ssim_values_and_vjp():
    from splatforge.providers.torch.gaussian.bound_ewa import scaffold_photometric
    from splatforge.studio.losses import paper_photometric_loss
    gen = torch.Generator(device="cuda").manual_seed(17)
    for h,w in ((5,8),(19,47)):
        x = torch.rand((w,h,3), generator=gen, device="cuda").transpose(0,1).requires_grad_()
        y = torch.rand((h,w,3), generator=gen, device="cuda")
        ref = paper_photometric_loss(x,y,.2)
        value = scaffold_photometric(x,y,.2)
        torch.testing.assert_close(value, ref, atol=1.e-5, rtol=1.e-5)
        dx, = torch.autograd.grad(value*2.1, x)
        baseline, = torch.autograd.grad(ref*2.1, x)
        torch.testing.assert_close(dx, baseline, atol=2.e-6, rtol=3.e-4)


def test_guided_and_uniform_sampling_respect_the_chord():
    from splatforge.studio.methods.gsdf_field import dtu_intervals, dtu_alpha
    origin = torch.tensor([0.,0.,-2.])
    rays = torch.tensor([[0.,0.,1.],[1.,0.,0.],[0.,0.,1.]])
    radius = torch.tensor(.7)
    ids, z, dz, start = dtu_intervals(origin, rays, radius, None, None, 1024)
    assert ids.tolist() == [0,2] and z.shape == (2,1024)
    assert torch.all(dz>0) and z.min()>=1.3 and z.max()<=2.7
    torch.testing.assert_close(start, torch.tensor([2.7,.1,2.7]))
    hint = torch.tensor([1.8, 1., 3.])
    field = lambda p: (p.new_zeros(len(p)), None)
    ids, z, dz, _ = dtu_intervals(origin, rays, radius, hint, field, 1024)
    assert ids.tolist() == [0] and z.shape == (1,128)
    assert torch.all(dz>=0) and z.min()>1.49 and z.max()<2.11
    sharp = torch.tensor(.3, requires_grad=True)
    sdf = (1.8-z).requires_grad_()
    alpha = dtu_alpha(sdf,-torch.ones_like(sdf),dz,sharp,30000)
    assert torch.all((0 <= alpha) & (alpha <= 1))
    torch.testing.assert_close(alpha[:,:-1].mean(), dtu_alpha(sdf, -torch.ones_like(sdf),dz,sharp,0)[:,:-1].mean())
    alpha.sum().backward()
    assert torch.isfinite(sdf.grad).all() and sharp.grad.abs()>0


def test_dtu_two_pass_mc_finds_displaced_sphere(tmp_path):
    pytest.importorskip("mcubes")
    from types import SimpleNamespace
    from splatforge.studio.methods.joint_sdf import SDFMesh
    model = SimpleNamespace(radius=.7, joint_updates=80)
    center = np.array([.15,-.21,.04])
    out = tmp_path/"dtu.ply"
    cfg = SimpleNamespace(mesh_resolution=32)
    report = SDFMesh._dtu(model,out,cfg,lambda x: np.linalg.norm(x-center,axis=-1)-.17)
    v = PlyData.read(out)["vertex"]
    xyz = np.stack([v[axis] for axis in "xyz"], axis=-1)
    assert len(xyz) == report["vertices"] and report["faces"]>0
    assert np.max(np.abs(np.linalg.norm(xyz-center,axis=1)-.17))<.001
    assert np.max(np.abs(np.asarray(report["bounds"])-center)) < .23


def test_dtu_background_caps_only_the_density_derivative():
    from splatforge.studio.methods.gsdf_field import _DensityActivation
    log = torch.tensor([-2.,1.,17.], requires_grad=True)
    mass = _DensityActivation.apply(log)
    torch.testing.assert_close(mass, log.exp())
    mass.sum().backward()
    torch.testing.assert_close(log.grad, torch.tensor([-2.,1.,15.]).exp())


def test_dtu_field_schedule_and_decay():
    from splatforge.studio.methods.joint_sdf import JointScene, JointPipeline
    from splatforge.studio.methods.gsdf_field import radiance_network
    cfg = methods.get("gsdf").default_config()
    cfg.model.geometry_profile = "dtu"
    cfg.model.hash_log2_size = 9
    cfg.densify.enabled = False
    pts = torch.tensor([[0.,0.,0.], [.3,.2,-.1]])
    scene = JointScene(pts, torch.zeros_like(pts), cfg.model, 42, dtu=True)
    pipe = object.__new__(JointPipeline)
    pipe.config, pipe.model = cfg, scene
    pipe.camera_extent = 1.
    from splatforge.studio.methods.scaffold_growth import ScaffoldGrowth
    pipe.densifier = ScaffoldGrowth(cfg.densify, scene, extent=1.)
    assert len(scene.radiance_bg) == 6
    scene.radiance_bg = radiance_network(8, background=True, legacy_background=True)
    old_head = list(scene.radiance_bg.parameters())
    opt = torch.optim.Adam(scene.parameter_groups(cfg.train), eps=1.e-15)
    for it, scale in [(0,.01), (1999,.01), (2000,.001), (20000,.0001), (25000,.00001)]:
        pipe.update_learning_rates(cfg.train.gaussian_warmup+it,opt)
        if it == 0:
            assert len(scene.radiance_bg) == 6 and scene.radiance_bg[2].weight.shape == (64, 64)
            group = next(g for g in opt.param_groups if g["name"] == "background")
            assert list(map(id, group["params"][-6:])) == list(map(id, scene.radiance_bg.parameters()))
            assert not set(group["params"]).intersection(old_head)
        rates = {g["name"]:g["lr"] for g in opt.param_groups}
        assert rates["variance"] == pytest.approx(.1*scale)
        assert rates["geometry"] == pytest.approx(scale) and rates["background"] == pytest.approx(scale)
    for net in (scene.density_bg, scene.radiance_bg):
        for layer in net:
            if isinstance(layer, torch.nn.Linear):
                assert layer.bias.abs().max()==0
                scaled_rms = layer.weight.square().mean().sqrt()*layer.in_features**.5
                assert 1.2 < scaled_rms < 1.6
    # A resumed update must preserve learned weights.
    with torch.no_grad():
        scene.density_bg[0].bias.fill_(.75)
    pipe.update_learning_rates(cfg.train.gaussian_warmup+10,opt)
    assert scene.density_bg[0].bias.mean()==.75
    param = scene.log_sharpness
    other = scene.params["log_scales"]
    param.grad = torch.zeros_like(param)
    other.grad = torch.zeros_like(other)
    old = other.detach().clone()
    early, late = scene.encoding.tables[0], scene.encoding.tables[-1]
    early.grad = torch.ones_like(early)
    late_before = late.detach().clone()
    pipe.after_backward(None)
    opt.step()
    assert opt.state[early]["step"] == opt.state[late]["step"] == 1
    assert opt.state[late]["exp_avg"].count_nonzero() == 0
    torch.testing.assert_close(late.detach(), late_before * (1-.01*.01), atol=1e-10, rtol=1e-5)
    torch.testing.assert_close(param.detach(), torch.tensor(.3*(1-.001*.01)))
    torch.testing.assert_close(other.detach(), old)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GSDF native grid and NerfAcc")
def test_joint_field_guidance_occupancy_and_gradient():
    pytest.importorskip("nerfacc")
    from splatforge.studio.methods.joint_sdf import JointScene
    from splatforge.studio.methods.gsdf_field import dtu_render, background_grid

    torch.manual_seed(12)
    cfg = methods.get("gsdf").default_config()
    cfg.model.geometry_profile = "dtu"
    cfg.model.hash_log2_size = 10
    points = torch.tensor([[-.3,.1,0.],[.1,.2,.3]], device="cuda")
    scene = JointScene(points, torch.zeros_like(points), cfg.model, 42, dtu=True, native_cuda=True)
    origin = points.new_tensor([.0,.0,-2.])
    rays = torch.nn.functional.normalize(torch.cat(
        (torch.rand(16,2,device="cuda")*.1-.05, torch.ones(16,1,device="cuda")),dim=-1),dim=-1)
    opt = torch.optim.Adam(scene.parameter_groups(cfg.train), eps=1.e-15)
    for stage in (0, 5001):
        scene.zero_grad(set_to_none=True)
        scene.joint_updates.fill_(stage)
        hint = None if stage == 0 else points.new_full((len(rays),), 1.55)
        rgb, valid, ids, depth, normals, opacity, eikonal, curvature, count = dtu_render(
            scene, origin, rays, hint, 32, stage)
        assert count > len(rays)*(128 if stage else 32)
        assert len(ids)==len(rays) and valid.all() and (opacity>0).all()
        assert torch.isfinite(normals).all() and (depth>0).all()
        assert stage == 0 or curvature.item()>0
        loss = rgb.mean() + depth.mean() + eikonal + .1*curvature
        assert loss.isfinite()
        loss.backward()
        for p in (scene.log_sharpness,scene.encoding.tables[0],scene.appearance_sdf[-2].bias,
                  scene.geometry[-1].bias, scene.density_bg[0].weight):
            assert p.grad is not None and torch.isfinite(p.grad).all()
        assert scene.log_sharpness.grad.abs()>0
        # Sphere initialization connects only XYZ at step zero. The first
        # update opens the grid weights for the next backward pass.
        if stage == 0:
            assert scene.geometry[0].parametrizations.weight.original1.grad[:, 3:].norm()>0
        else:
            assert scene.encoding.tables[0].grad.norm()>0
        assert scene.encoding.tables[4].grad is None
        opt.step()
    restored = JointScene(points, torch.zeros_like(points), cfg.model, 42, dtu=True, native_cuda=True)
    restored.occupancy = background_grid(scene.device)
    restored.load_state_dict(scene.state_dict())
    assert restored.occupancy.binary.any() and int(restored.joint_updates)==5001


@pytest.mark.skipif(not torch.cuda.is_available(), reason="scaffold tile pruning")
def test_ellipse_tile_culling_keeps_composite_and_derivatives():
    from splatforge.providers.torch.gaussian.bound_ewa import _Composite, _bins
    n, width, height = 128, 61, 51
    g = torch.Generator(device="cuda").manual_seed(711)
    values = torch.rand(n,16,generator=g,device="cuda")
    values[:,:2] = values[:,:2]*112-25
    values[:,2] = .002+values[:,2]**4
    values[:,4] = .003+values[:,4]**3
    values[:,3] = torch.linspace(-.9999,.9999,n,device="cuda")*(values[:,2]*values[:,4]).sqrt()
    values[:,7] += .2
    active = values[:,7] > 0
    lo, hi = torch.zeros_like(values[:,:2]), torch.full_like(values[:,:2],4.)
    k = torch.eye(3,device="cuda")
    values.requires_grad_()
    images, gradients, sizes = [], [], []
    vector = torch.rand(height,width,10,device="cuda",generator=g)
    vector[::2, :, 4:] = 0.
    for trim in (False, True):
        bins, ids = _bins(values,lo,hi,active,width,height,clip_ellipse=trim)
        image = _Composite.apply(values,bins,ids,k,width,height,trim)
        gradient, = torch.autograd.grad(image,values,vector)
        sizes.append(int(bins[-1]))
        images.append(image)
        gradients.append(gradient)
    assert sizes[1] < .7*sizes[0]
    torch.testing.assert_close(images[0],images[1],atol=2.e-5,rtol=2.e-5)
    torch.testing.assert_close(gradients[0],gradients[1],atol=3.e-4,rtol=1.e-4)
