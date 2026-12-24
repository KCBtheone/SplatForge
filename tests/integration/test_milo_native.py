"""Independent checks for the MILo base training and surface operators."""
from unittest import skipUnless

import torch
import torch.nn.functional as F

from splatforge.gaussian import SurfaceOperators
from splatforge.providers.torch.gaussian import milo_splat as splat
from splatforge.providers.torch.gaussian.reference import alpha_composite_batch, pixel_rays, sh_color
from splatforge.studio.cameras import Camera
from splatforge.studio.config import RenderConfig, ModelConfig
from splatforge.studio.milo_population import gaussian_contributions
from splatforge.studio.model import GaussianScene
from splatforge.studio.renderers import GaussianView, project_geometry


def volume_fixture(device):
    generator = torch.Generator().manual_seed(91)
    def rand(*shape):
        return torch.rand(*shape, generator=generator).to(device)
    n = 77
    xyz = rand(n, 3)-.5
    xyz[:, 2] = 2 + torch.arange(n, device=device) / n
    model = GaussianScene(xyz, rand(n, 3), ModelConfig(), 1)
    with torch.no_grad():
        model.params['log_scales'].copy_((.07+.21*rand(n, 3)).log())
        model.params['opacity_logits'].copy_(2*rand(n)-.5)
        model.params['quats'].copy_(rand(n, 4)-.5)
        model.params['sh'].copy_(.2*rand(n, 16, 3)-.1)
        model.active_sh_degree.fill_(3)
    k = xyz.new_tensor([[19.,0.,9.7],[0.,18.,6.2],[0.,0.,1.]])
    pose = torch.eye(4, device=device)
    pose[0, 3] = .075
    return model, Camera(k, pose, 19, 13), RenderConfig(tile_size=8)


def direct_rows(scene, camera, config):
    means, _, cov, j, xy, _, filtered = project_geometry(
        scene, camera, SurfaceOperators(), config.eps2d, config.near)
    radial = F.normalize(means, dim=-1)
    basis = torch.cat((j, radial[:, None]), 1)
    transformed = basis @ cov @ basis.transpose(1, 2)
    slope = (transformed[:, 2:3, :2] @ torch.linalg.inv(transformed[:, :2, :2]))[:, 0]
    normal = F.normalize((slope[:, :, None]*j).sum(1)-radial, dim=-1)
    inv = torch.linalg.inv(filtered)
    conic = torch.stack((inv[:, 0, 0], inv[:, 0, 1], inv[:, 1, 1]), -1)
    rgb = sh_color(scene.sh, scene.means-camera.origin, degree=scene.sh_degree)
    return torch.cat((xy, conic, scene.opacities[:, None], means.norm(dim=1, keepdim=True),
                      slope, normal, rgb, torch.zeros_like(xy[:, :1])), 1)


def direct_view(rows, camera, cfg):
    rays = pixel_rays(camera.K, width=camera.width, height=camera.height).reshape(-1, 3)
    uv = (rays @ camera.K.T)[:, :2]
    delta = uv[None]-rows[:, None, :2]
    delta.retain_grad()
    x, y = delta.unbind(2)
    xx, xy, yy = rows[:, 2:5].unbind(1)
    q = xx[:, None]*x*x + 2*xy[:, None]*x*y + yy[:, None]*y*y
    z = (rows[:, 6, None]+(delta*rows[:, None, 7:9]).sum(2)) / rays.norm(dim=1)
    live = (q<=cfg.sigma_extent**2) & (z>cfg.near) & (z<cfg.far)
    alpha = torch.where(live, rows[:, 5, None]*torch.exp(-q/2), 0.)
    normal = rows[:, None, 9:12].expand(-1, len(uv), -1)
    rgb, a, zn, n, _, _, median, _ = alpha_composite_batch(
        alpha[None], rows[None, :, 12:15], z[None], normal[None], distortions="none")
    img = torch.cat((rgb, a[..., None], zn[..., None], n, median[..., None]), -1)
    return img.view(camera.height, camera.width, 9), delta


def test_milo_native_config():
    import pytest
    from splatforge.studio.config import load_config
    args = ["data.source=scan24"]
    legacy = load_config(method="milo", overrides=args)
    assert legacy.milo.photometric_reduction == "pixel-mean" and legacy.train.steps == 18000
    with pytest.raises(ValueError, match="author_recipe"):
        load_config(method="milo", overrides=args + ["render.backend=cuda-milo"])
    cfg = load_config(method="milo", overrides=args + ["render.backend=cuda-milo", "author_recipe=true"])
    assert cfg.model.paper_sh_lr_split and cfg.train.steps == 30000
    assert cfg.milo.topology_backend == "cgal" and cfg.milo.mesh_backend == "cuda-edge-aa-supported"


def test_pivot_box_support_remaps_live_edges_and_gradients():
    from splatforge.studio.milo_mesh import PivotMesh
    from splatforge.studio.milo_surface import supported_mesh

    sites = torch.zeros(18, 3)
    sites[9:] = torch.tensor([10., 0., 0.])
    sites[1:3, 0] = torch.tensor([1., -1.])
    v = torch.randn(5, 3, requires_grad=True)
    pairs = torch.tensor([[0, 9], [0, 1], [1, 9], [0, 2], [1, 2]], dtype=torch.int32)
    mesh = PivotMesh(v, torch.tensor([[0, 3, 1], [3, 1, 4], [4, 2, 0]], dtype=torch.int32), pairs)
    fixed = supported_mesh(mesh, sites, torch.zeros(2, 3))
    assert fixed.faces.tolist() == [[1, 0, 2]]
    assert fixed.source_edges.tolist() == [[0, 1], [0, 2], [1, 2]]
    fixed.vertices.sum().backward()
    assert v.grad[:, 0].tolist() == [0., 1., 0., 1., 1.]
    # The same connectivity must be reconsidered after the pivots move.
    sites[9:] = torch.tensor([2., 0., 0.])
    moved = supported_mesh(mesh, sites, torch.zeros(2, 3))
    assert len(moved.faces) == 3


def test_interior_evidence_does_not_cut_a_rendered_face():
    from types import SimpleNamespace
    from splatforge.studio.milo_mesh import PivotMesh
    from splatforge.studio.milo_pipeline import MiloPipeline
    from splatforge.studio.milo_raster import MeshRender

    sites = torch.zeros(18, 3)
    sites[9:, 0] = 10
    mesh = PivotMesh(torch.ones(4, 3), torch.tensor([[0, 1, 2], [0, 1, 3]]),
                     torch.tensor([[0, 1], [0, 2], [0, 3], [0, 9]]))
    ids = torch.tensor([[0, 1, -1]], dtype=torch.int32)
    image = MeshRender(torch.ones(1, 3, 1), None, ids >= 0, ids)
    cfg = SimpleNamespace(mesh_backend="cuda-edge-aa-trusted-interior")
    p = SimpleNamespace(config=SimpleNamespace(milo=cfg), _training_samples=lambda: [{"camera": None}],
                        mesh_renderer=SimpleNamespace(render=lambda mesh, camera: image))
    sample, = MiloPipeline._mesh_depth_observations(p, mesh, sites=sites, log_scales=torch.zeros(2, 3))
    assert sample.valid.tolist() == [[True, False, False]]
    assert image.valid.tolist() == [[True, True, False]]
    assert sample.depth is image.depth and len(mesh.faces) == 2


def test_milo_factored_conditioning():
    model, camera, cfg = volume_fixture("cpu")
    scene = GaussianView.from_model(model)
    actual, _, _ = splat.projection(scene, camera, cfg)
    reference = direct_rows(scene, camera, cfg)
    torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-4)
    variables = list(model.params.values())
    adjoint = torch.sin(torch.arange(actual.numel()).reshape_as(actual)*.19)
    ga = torch.autograd.grad(actual, variables, adjoint, retain_graph=True)
    gb = torch.autograd.grad(reference, variables, adjoint)
    for left, right in zip(ga, gb):
        torch.testing.assert_close(left, right, atol=3e-4, rtol=3e-3)


def check_native_volume(*, dtu=False):
    model, camera, cfg = volume_fixture("cuda")
    if dtu:
        cfg.eps2d, cfg.near, cfg.far, cfg.background = 0., .2, 100., (0., 0., 0.)
    scene = GaussianView.from_model(model)
    renderer = splat.MiloSplat(cfg, mode="radegs")
    expected, delta = direct_view(direct_rows(scene, camera, cfg), camera, cfg)
    ref = splat.decode(expected, None, None, cfg.background)
    actual = renderer.render(scene, camera)
    variables = list(model.params.values())
    def stack(result):
        return torch.cat((result.rgb, result.alpha, result.depth, result.normals, result.median_depth), 2)
    a, b = stack(actual), stack(ref)
    torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-4)
    adjoint = .1*torch.cos(torch.arange(a.numel(), device=a.device).reshape_as(a)*.17)
    ga = torch.autograd.grad(a, variables, adjoint, retain_graph=True)
    gb = torch.autograd.grad(b, variables, adjoint)
    for left, right in zip(ga, gb):
        torch.testing.assert_close(left, right, atol=3e-4, rtol=3e-3)
    torch.testing.assert_close(actual.projected_means.grad, -delta.grad.sum(1), atol=3e-4, rtol=3e-3)
    torch.testing.assert_close(actual.projected_means.absgrad, delta.grad.abs().sum(1), atol=3e-4, rtol=3e-3)
    stats = renderer.contributions(model, camera, include_depth=True)
    oracle = gaussian_contributions(model, camera, cfg, SurfaceOperators(), include_depth=True)
    assert (stats.valid == oracle.valid).all()
    for key in ("critical_strength", "importance", "depth"):
        torch.testing.assert_close(getattr(stats, key), getattr(oracle, key), atol=3e-5, rtol=3e-4)
    return {"image_max":float((a-b).abs().max()),
            "vjp_max":max(float((l-r).abs().max()) for l,r in zip(ga, gb)),
            "contribution_max":float((stats.importance-oracle.importance).abs().max())}


@skipUnless(torch.cuda.is_available(), "native CUDA required")
def test_milo_volume():
    check_native_volume()


@skipUnless(torch.cuda.is_available(), "native CUDA required")
def test_milo_dtu_native_volume():
    check_native_volume(dtu=True)



def topology_fixture(device):
    # Multiple neighbours share the first face. Add separated cells for all
    # sixteen sign patterns, including the no-surface and quad cases.
    from splatforge.studio.milo_mesh import marching_tetrahedra
    points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [0., 0., -1.]]
    cells = [[0, 1, 2, 3], [0, 2, 1, 4]]
    sdf = [-.3, .7, -.3, -.3, -.3]
    for mask in range(16):
        start = len(points)
        cells.append([start+j for j in range(4)])
        points.extend([[x+2*mask+2, y, z] for x,y,z in points[:4]])
        sdf.extend([(-1 if mask & (1<<j) else 1)*(.15+.1*j) for j in range(4)])
    p = torch.tensor(points, device=device, requires_grad=True)
    s = torch.tensor(sdf, device=device, requires_grad=True)
    c = torch.tensor(cells, device=device)
    return p, s, c, marching_tetrahedra(p, c, s)


def test_shared_topology_incidence():
    from splatforge.studio.milo_surface import EdgeTable
    from splatforge.studio.milo_mesh import _EDGES

    p, s, cells, ref = topology_fixture("cpu")
    table = EdgeTable(cells, len(p))
    assert len(table.edges) == 16*6+9
    original = cells[:, torch.tensor(_EDGES)].sort(-1).values
    assert (table.edges[table.lookup.long()] == original).all()
    left, right = table.edges.T.long()
    live = (s[left] < 0) != (s[right] < 0)
    assert len(ref.faces) == 22 and int(live.sum()) == len(ref.vertices)


def check_native_mesh():
    from splatforge.studio.milo_surface import EdgeTable, triangulate
    from splatforge.studio.milo_mesh import marching_tetrahedra

    p, s, cells, ref = topology_fixture("cuda")
    table = EdgeTable(cells, len(p))
    errors = []
    for values in (s, s+torch.where(s > 0, -.18, .07)):
        if values is not s:
            ref = marching_tetrahedra(p, cells, values)
        m = table.extract(p, values)
        assert (m.source_edges == ref.source_edges).all()
        assert (m.faces == ref.faces).all()
        torch.testing.assert_close(m.vertices, ref.vertices, atol=3e-5, rtol=3e-4)
        g = torch.cos(torch.arange(m.vertices.numel(),device=p.device).reshape_as(m.vertices))
        ga = torch.autograd.grad(m.vertices, (p, values), g)
        gb = torch.autograd.grad(ref.vertices, (p, values), g)
        for a,b in zip(ga, gb):
            torch.testing.assert_close(a, b, atol=3e-4, rtol=3e-3)
            errors.append(float((a-b).abs().max()))
    tet = triangulate(p[:4])
    assert tet.shape == (1, 4) and tet[0].sort().values.tolist() == [0, 1, 2, 3]
    return max(errors)


def check_raster(device):
    from splatforge.studio.milo_mesh import PivotMesh

    front = [[-4.,-8.,2.],[3.5,-8.,2.],[3.5,12.,2.]]
    back = [[-40.,-40.,4.],[48.,-40.,4.],[4.,80.,4.]]
    v = torch.tensor(front+back, device=device, requires_grad=True)
    f = torch.tensor([[0,1,2],[3,4,5]], device=device)
    mesh = PivotMesh(v, f, None)
    camera = Camera(torch.eye(3,device=device),torch.eye(4,device=device),4,3)
    if device=="cuda":
        from splatforge.studio.milo_surface import EdgeMeshRenderer
        renderer = EdgeMeshRenderer(.01, 100.)
    else:
        from splatforge.studio.milo_raster_reference import IndependentMeshRenderer
        renderer = IndependentMeshRenderer(.01, 100.)
    out = renderer.render(mesh, camera)
    assert int(out.face_ids[1,1])==0 and int(out.face_ids[1,2])==1
    torch.testing.assert_close(out.depth[1,1,0], v.new_tensor(2.5), atol=3e-5, rtol=3e-4)
    dz, = torch.autograd.grad(out.depth[1,1,0], v, retain_graph=True)
    torch.testing.assert_close(dz[:3,0].sum(), v.new_tensor(-1.), atol=3e-4, rtol=3e-3)
    if device=="cuda":
        def plane(triangle, x):
            a,b,c = triangle
            n = torch.linalg.cross(b-a, c-a)
            z = (a@n)/(v.new_tensor([x,1.5,1.])@n)
            return z, F.normalize(n,dim=0)
        z, normal = plane(v[:3],1.5)
        zb, _ = plane(v[3:],2.5)
        xy = v[1:3,:2]/v[1:3,2:3]
        x_edge = xy[0,0]+(xy[1,0]-xy[0,0])*(1.5-xy[0,1])/(xy[1,1]-xy[0,1])
        ref = z+(2.-x_edge)*(zb-z)+.37*normal[0]+.17*normal[1]
        scalar = out.depth[1,1,0]+.37*out.normals[1,1,0]+.17*out.normals[1,1,1]
        ga, = torch.autograd.grad(scalar, v)
        gb, = torch.autograd.grad(ref, v)
        torch.testing.assert_close(ga, gb, atol=3e-4, rtol=3e-3)
        return float((ga-gb).abs().max())


def test_silhouette_coverage_and_derivative():
    check_raster("cpu")


@skipUnless(torch.cuda.is_available(), "native CUDA required")
def test_mesh_native():
    check_native_mesh()
    check_raster("cuda")


def test_milo_dtu_export_is_explicit():
    from types import SimpleNamespace
    import pytest
    from splatforge.studio.exporters import exporters
    from splatforge.studio.milo_export import MILoDTUExporter, MILoExporter

    assert isinstance(exporters.get("milo")(), MILoExporter)
    exporter = exporters.get("milo-dtu")()
    assert isinstance(exporter, MILoDTUExporter)
    assert isinstance(exporters.get("milo-dtu-median")(), MILoDTUExporter)
    assert isinstance(exporters.get("milo-dtu-vbg")(), MILoDTUExporter)
    with pytest.raises(ValueError, match="trained cuda-milo"):
        exporter.export(None, None, SimpleNamespace(kind="method"))


def test_milo_dtu_preserves_pixel_rays_and_expected_z():
    from types import SimpleNamespace
    import pytest
    from splatforge.studio.milo_export import _dtu_view

    k = torch.tensor([[7., 0., 2.25], [0., 9., .875], [0., 0., 1.]])
    camera = Camera(k.clone(), torch.eye(4), 3, 2)
    mask = torch.tensor([[1., .5, .49], [1., 1., 1.]])
    image = SimpleNamespace(rgb=torch.ones(2, 3, 3),
                            depth=torch.tensor([[1.2, 2.1, 2.4], [0., 8., -1.]])[..., None])
    pipeline = SimpleNamespace(render=lambda camera: image)
    sample = {"camera": camera, "mask": mask[..., None]}
    rgb, z, adjusted = _dtu_view(pipeline, sample)
    torch.testing.assert_close(torch.from_numpy(z), torch.tensor([[1.2, 2.1, 0.], [0., 0., 0.]]))
    assert rgb.shape == (2, 3, 3)
    torch.testing.assert_close(camera.K, k)
    pixel = torch.tensor([1., 0., 1.])
    ray = torch.linalg.solve(torch.from_numpy(adjusted), pixel)
    torch.testing.assert_close(ray, pixel_rays(k, width=3, height=2)[0, 1])
    image.median_depth = torch.tensor([[1., 0., 1.5], [0., 8., 3.]])[..., None]
    _, median, _ = _dtu_view(pipeline, sample, median=True)
    # A ray that never accumulated 50 percent opacity stays absent.
    torch.testing.assert_close(torch.from_numpy(median), torch.tensor([[1., 0., 0.], [0., 0., 3.]]))
    image.median_depth[0, 1] = .75
    _, clipped, _ = _dtu_view(pipeline, sample, median=True, depth_min=1.)
    torch.testing.assert_close(torch.from_numpy(clipped), torch.from_numpy(median))
    assert _dtu_view(pipeline, sample, median=True)[1][0, 1] == .75
    image.depth[0, 0] = float('nan')
    with pytest.raises(FloatingPointError):
        _dtu_view(pipeline, sample)


def test_progressive_config_and_original_resume():
    import pytest
    from splatforge.studio.config import load_config
    from splatforge.studio.trainer import check_resume_configuration

    base = load_config(method="milo", overrides=["data.source=scan24"])
    stored = base.to_dict()
    stored.pop("author_recipe")
    check_resume_configuration(base, stored)
    args = ["data.source=scan24", "render.backend=cuda-milo", "author_recipe=true"]
    dtu = load_config(method="milo", overrides=args)
    assert dtu.train.steps == 30000 and dtu.densify.stop == 15000 and dtu.model.paper_decoupled_appearance
    assert dtu.milo.pivot_gaussians * 9 == 5400000 and dtu.render.eps2d == 0.
    short = load_config(method="milo", overrides=args+["train.steps=601"])
    assert short.train.steps == 601
    check_resume_configuration(dtu, short.to_dict())
    assert dtu.loss.geometric_start == 7000 and dtu.train.opacity_lr == .05
    actual = args + ["loss.geometric_start=15000", "train.opacity_lr=0.025"]
    benchmark = load_config(method="milo", overrides=actual)
    assert benchmark.loss.geometric_start == 15000 and benchmark.loss.multiview == 0.
    assert benchmark.train.steps == 30000 and benchmark.train.opacity_lr == .025
    check_resume_configuration(benchmark, load_config(method="milo", overrides=actual+["train.steps=601"]).to_dict())
    with pytest.raises(ValueError, match="resume configuration"):
        check_resume_configuration(benchmark, short.to_dict())
    with pytest.raises(ValueError, match="opacity_lr"):
        load_config(method="milo", overrides=args+["loss.geometric_start=15000"])
    with pytest.raises(ValueError, match="resume configuration"):
        check_resume_configuration(dtu, stored)
    with pytest.raises(ValueError, match="cuda-milo"):
        load_config(method="milo", overrides=["data.source=scan24", "author_recipe=true"])


def test_progressive_clone_split_and_opacity_recovery():
    from splatforge.studio.config import load_config
    from splatforge.studio.milo_population import ProgressiveDensifier
    from splatforge.integrations.radegs_filter3d import convolve_fields

    cfg = load_config(method="milo", overrides=["data.source=scan24", "author_recipe=true",
                                                 "render.backend=cuda-milo"])
    points = torch.eye(3)
    m = GaussianScene(points, torch.ones_like(points), cfg.model, 2)
    with torch.no_grad():
        m.params["log_scales"].copy_(torch.tensor([.005, .05, .005]).log()[:, None])
    opt = torch.optim.Adam(m.parameter_groups(cfg.train), eps=1.e-15)
    (m.means.sum()+m.opacities.sum()).backward()
    opt.step()
    d = ProgressiveDensifier(cfg.densify, m)
    d.gradient[0] = .001
    d.absolute[1] = .01
    d.observations.fill_(1.)
    d.grow(m, opt)
    assert m.count == 5 and d.absolute.size() == (5,)
    assert (opt.state[m.means]['exp_avg'][2:] == 0).all()
    assert (opt.state[m.means]['exp_avg'][:2] > 0).all()
    d.absolute[1] = .01
    restored = ProgressiveDensifier(cfg.densify, m)
    restored.load_state_dict(d.state_dict())
    assert float(restored.absolute[1]) > 0
    sigma = torch.full_like(m.opacities, .001)
    restored.reset_opacity(m, opt, sigma)
    _, effective = convolve_fields(m.scales, m.opacities, sigma)
    torch.testing.assert_close(effective, torch.full_like(effective, .01))
    assert (opt.state[m.params['opacity_logits']]['exp_avg_sq'] == 0).all()


def test_moving_site_reset_preserves_unseen_and_optimizer_binding():
    from types import SimpleNamespace
    from splatforge.studio.milo_pipeline import MiloPipeline
    raw = torch.nn.Parameter(torch.zeros(1, 9))
    model = SimpleNamespace(means=torch.zeros(1, 3), quats=torch.tensor([[1., 0., 0., 0.]]),
                            params={'log_scales': torch.zeros(1, 3)})
    seen = torch.arange(9) != 1
    p = SimpleNamespace(model=model, mesh_state=SimpleNamespace(raw_sdf=raw), population_events={'sdf_fusion': 0},
                        _initial_field=lambda sites: (torch.atanh(torch.full((1, 9), .5)), seen, .002))
    MiloPipeline._fuse_moving_sites(p)
    assert p.mesh_state.raw_sdf is raw and p.population_events['sdf_fusion'] == 1
    assert raw[0, 1] == 0
    torch.testing.assert_close(raw[0, seen].tanh(), torch.full((8,), .2))


def test_radegs_pairs_are_separate_and_must_start_before_geometry():
    import pytest
    from types import SimpleNamespace
    from splatforge.studio.config import load_config
    from splatforge.studio.milo_pipeline import MiloPipeline
    from splatforge.studio.trainer import check_resume_configuration
    from splatforge.providers.torch.gaussian.milo_match import camera_pairs
    args = ["data.source=scan24", "render.backend=cuda-milo", "author_recipe=true"]
    original = load_config(method="milo", overrides=args)
    target = load_config(method="milo", overrides=args+["loss.multiview=1.0"])
    assert original.loss.multiview == 0 and target.loss.multiview_geometry == .02
    assert target.loss.multiview_photometric == .3 and target.loss.patch_stride == 1
    with pytest.raises(ValueError, match="resume configuration"):
        check_resume_configuration(target, original.to_dict())
    with pytest.raises(ValueError, match="0 or 1"):
        load_config(method="milo", overrides=args+["loss.multiview=0.5"])
    with pytest.raises(ValueError, match="paper losses"):
        load_config(method="milo", overrides=["data.source=scan24", "loss.multiview=1.0"])
    a = Camera(torch.eye(3), torch.eye(4), 9, 10)
    b = Camera(torch.eye(3), torch.eye(4), 9, 10)
    b.world_to_camera[1, 3] = .1
    with pytest.raises(ValueError, match="partner"):
        camera_pairs([a, a], [0, 1])
    p = SimpleNamespace(dtu=True, config=original, completed_step=7000, cameras=[a, b],
                        data=SimpleNamespace(train_indices=[22, 25]), mesh_state=SimpleNamespace(active=False))
    p._setup_pairs = lambda: MiloPipeline._setup_pairs(p)
    with pytest.raises(ValueError, match="before geometric"):
        MiloPipeline.enable_radegs_pairs(p)
    p.completed_step = 5000
    MiloPipeline.enable_radegs_pairs(p)
    assert p.pairs == {22: [25], 25: [22]}
    check_resume_configuration(target, p.config.to_dict())


def _pair_inputs(device):
    rows = torch.zeros(6, 16, device=device)
    rows[:, :9] = rows.new_tensor([
        [3.1,2.6,1.,.03,.82,.0002,1.2,.03,-.04],
        [2.4,3.2,.7,.03,.42,.52,1.5,.04,.03],
        [3.,3.,.22,.01,.25,.97,2.,-.013,.012],
        [2.7,3.5,.35,.023,.1,.89,2.6,-.04,.035],
        [3.,3.,.1,.01,.11,.999,3.,.12,-.08],
        [3.,3.,.1,.01,.11,.999,3.6,.02,.07]])
    xy = rows.new_tensor([[2.1,3.4],[3.,3.],[4.2,4.07],[-.1,3.],[8.,5.]])
    pose = torch.eye(4, device=device)
    pose[:3, 3] = pose.new_tensor([.078, -.09, .013])
    k = rows.new_tensor([[19.,0.,9.7],[0.,18.,7.2],[0.,0.,1.]])
    gray = torch.rand((2,15,19), generator=torch.Generator().manual_seed(17)).to(device)
    ids = torch.tensor([0, 7*19+8, 8*19+9, 5*19+6, 11*19+12], device=device)
    planes = rows.new_tensor([[.07,.02,-.4],[-.1,.02,-.57],[.05,-.13,-.41],
                              [.08,-.04,-.37],[.04,.11,-.49]])
    return rows.requires_grad_(), xy.requires_grad_(), planes.requires_grad_(), gray, ids, pose, k


def _pair_reference(rows, xy, planes, gray, ids, pose, k):
    x, y = (xy[:, None] - rows[None, :, :2]).unbind(-1)
    power = rows[:,2]*x*x + 2*rows[:,3]*x*y + rows[:,4]*y*y
    alpha = (torch.exp(-power/2)*rows[:,5]).clamp_max(.99)
    alpha = torch.where(alpha >= 1/255, alpha, 0.)
    trans = (1-alpha).cumprod(1)
    weights = F.pad(trans[:, :-1], (1,0), value=1.) * alpha * (trans >= 1.e-4)
    ranges = (rows[:,6]+x*rows[:,7]+y*rows[:,8])
    mean = (weights*ranges).sum(1) / weights.sum(1).clamp_min(1.e-7)
    mean = torch.where(((xy >= 0)&(xy < 8)).all(1), mean, 0.)

    h, w = gray.shape[-2:]
    r = torch.arange(-3, 4, device=k.device, dtype=k.dtype)*.5
    centers = torch.stack((ids % w, ids // w), 1)
    uv = centers[:,None] + .5 + torch.cartesian_prod(r,r)[None]
    rays = F.pad(uv, (0,1),value=1.) @ torch.linalg.inv(k).T
    world = rays / -(rays*planes[:,None]).sum(-1,keepdim=True)
    p = (world @ pose[:3,:3].T + pose[:3,3]) @ k.T
    other = p[:,:,:2]/p[:,:,2:]
    extent = k.new_tensor([w,h])
    def sample(img, points):
        grid = (points-.5)/(extent-1)*2-1
        values = F.grid_sample(img[None,None],grid[None],align_corners=True)[0,0]
        return values-values.mean(1,keepdim=True)
    a,b = sample(gray[0],uv),sample(gray[1],other)
    va,vb = a.square().sum(1),b.square().sum(1)
    valid = (va>5.e-6)&(vb>5.e-6)
    for pixels in (uv,other):
        valid &= ((pixels>.5)&(pixels<extent-.5)).all(2).all(1)
    photo = 1.-(a*b).sum(1).square()/(va*vb+1.e-8)
    return mean, torch.where(valid,photo.clamp_min(0.),1.)


def test_pair_reference_masks_and_real_derivatives():
    inputs = _pair_inputs("cpu")
    ranges, photo = _pair_reference(*inputs)
    assert (ranges[:3]>0).all() and (ranges[3:]==0).all()
    assert photo[0]==1 and (photo[1:] < 1).all()
    gradients = torch.autograd.grad(ranges.sum()+photo.sum(),inputs[:3])
    assert all(torch.isfinite(g).all() and g.abs().max()>0 for g in gradients)
    assert not gradients[0][0].count_nonzero() and not gradients[2][0].count_nonzero()


def check_pair_cuda():
    from splatforge.providers.torch.gaussian.milo_match import _Range, _Correlation
    inputs = _pair_inputs("cuda")
    rows, xy, planes, gray, ids, pose, k = inputs
    offsets = torch.tensor([0,len(rows)], device="cuda",dtype=torch.int32)
    members = torch.arange(len(rows), device="cuda",dtype=torch.int32)
    actual = (_Range.apply(rows,xy,offsets,members,8,8),
              _Correlation.apply(planes,ids,gray[0],gray[1],pose,k,k))
    expected = _pair_reference(*inputs)
    incoming = rows.new_tensor([.95,-.6,.34,.78,-.73])
    a = torch.autograd.grad(actual,inputs[:3],(incoming,incoming))
    b = torch.autograd.grad(expected,inputs[:3],(incoming,incoming))
    errors = {}
    for name, p, q in zip(["range","patch","splats","ray","planes"], (*actual,*a), (*expected,*b)):
        torch.testing.assert_close(p,q,rtol=2.e-4,atol=3.e-5)
        errors[name] = float((p-q).abs().max())
    assert all(g.isfinite().all() and g.abs().max()>0 for g in a)
    flat = _Correlation.apply(planes,ids,torch.zeros_like(gray[0]),gray[1],pose,k,k)
    assert (flat==1).all() and not torch.autograd.grad(flat.sum(),planes)[0].count_nonzero()
    return errors


@skipUnless(torch.cuda.is_available(), "CUDA required")
def test_pair_cuda_matches_physical_rays_and_gradients():
    check_pair_cuda()
