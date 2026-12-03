import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from splatforge.integrations.radegs_filter3d import convolve_fields
from splatforge.studio.cameras import Camera
from splatforge.studio.methods import methods
from splatforge.studio.methods.stochastic_filter import training_sigma
from splatforge.studio.methods.surface_rays import SurfaceRayRenderer
from splatforge.studio.renderers import GaussianView


def test_filtered_projected_opacity_against_cuda(monkeypatch):
    mode = os.environ.get("SPLATFORGE_REFERENCE_METHOD")
    if mode not in ("sof", "gggs"):
        pytest.skip("requires a SOF or GGGS CUDA reference environment")
    import diff_gaussian_rasterization as ext

    def tensor(x):
        return torch.tensor(x, dtype=torch.float32, device="cuda")
    h, w, fx, fy = 25, 31, 29., 30.
    k = tensor([[fx,0.,w/2],[0.,fy,h/2],[0.,0.,1.]])
    cam = Camera(k,torch.eye(4,device="cuda"),w,h)
    projection = tensor([[2*fx/w,0.,0.,0.],[0.,2*fy/h,0.,0.],[0.,0.,100/99.99,-1/99.99],[0.,0.,1.,0.]]).T.contiguous()
    settings = dict(image_height=h,image_width=w,tanfovx=w/(2*fx),tanfovy=h/(2*fy),bg=tensor([0,0,0]),
                    scale_modifier=1.,viewmatrix=cam.world_to_camera,projmatrix=projection,
                    sh_degree=0,campos=cam.origin,prefiltered=False,debug=False)
    means = tensor([[.12,-.075,2.06],[-.09,.11,2.25]]).requires_grad_()
    widths = tensor([[.33,.39,.16],[.27,.32,.19]]).requires_grad_()
    logits = tensor([1.46,.94]).requires_grad_()
    quats = tensor([[.92,.12,-.23,.03],[1.,.13,.07,-.09]]).requires_grad_()
    sh = tensor([[[.31,-.15,.23]],[[.17,.21,-.03]]])
    sigma = training_sigma(means,[cam],mode)
    extra = {}
    if mode == "sof":
        sort = ext.ExtendedSettings()
        sort.sort_settings.sort_mode = ext.SortMode(3)
        sort.sort_settings.sort_order = ext.GlobalSortOrder(3)
        sort.load_balancing = sort.culling_settings.rect_bounding = sort.culling_settings.tight_opacity_bounding = True
        settings.update(settings=sort,inv_viewprojmatrix=projection.inverse().contiguous(),debug_data=ext.DebugVisualization())
        official_sigma = means.new_full((2,1),-1)
        ext._C.compute_filter_3d(means.detach(),cam.world_to_camera.T.contiguous()[None],w,h,fx,fy,official_sigma)
        torch.testing.assert_close(sigma,official_sigma[:,0])
        extra["filter_3d"] = official_sigma
        s, a = widths, logits.sigmoid()
    else:
        settings.update(sg_degree=0,kernel_size=0.,require_depth=True)
        extra.update(sg_axis=means.new_empty(2,0,3),sg_sharpness=means.new_empty(2,0,1),sg_color=means.new_empty(2,0,3))
        expected_sigma = means[:,2].detach() / fx * (.2**.5)
        torch.testing.assert_close(sigma,expected_sigma)
        s = (widths.square() + expected_sigma[:,None].square()).sqrt()
        a = logits.sigmoid() * (widths / s).prod(-1)
    raster = ext.GaussianRasterizer(ext.GaussianRasterizationSettings(**settings))
    ref = raster(means3D=means,means2D=torch.zeros_like(means),scales=s,rotations=F.normalize(quats,dim=-1),
                 opacities=a[:,None],shs=sh,**extra)
    alpha = ref[0][7] if mode == "sof" else ref[3].reshape(h,w)
    smooth, compensated = convolve_fields(widths,logits.sigmoid(),sigma)
    view = GaussianView(means,quats,smooth,compensated,sh,0)
    own = SurfaceRayRenderer(methods.get(mode).default_config().render,mode=mode).render(view,cam).alpha[...,0]
    torch.testing.assert_close(own,alpha,atol=5e-4,rtol=4e-4)
    vjp = torch.linspace(-.65,.87,h*w,device="cuda").reshape(h,w)
    params = (means,widths,quats,logits)
    for name,x,y in zip(("means","scales","rotation","logits"),
                         torch.autograd.grad(alpha,params,vjp),torch.autograd.grad(own,params,vjp)):
        torch.testing.assert_close(x,y,atol=.004,rtol=.004,msg=lambda msg:f"{mode} {name} {msg}")
    _compare_mesh_field(monkeypatch, mode, cam, view, raster)


@torch.no_grad()
def _compare_mesh_field(monkeypatch, mode, camera, view, raster):
    from splatforge.studio.methods import stochastic_mesh

    queries = view.means.new_tensor([[.09,-.02,1.75],[.12,-.06,1.97],[.08,.02,2.12],
                                     [-.04,.12,2.35],[.61,-.45,2.16],[.04,.10,2.63]])
    kwargs = dict(points3D=queries,means3D=view.means,opacities=view.opacities[:,None],
                  scales=view.scales,rotations=F.normalize(view.quats,dim=-1))
    if mode == "sof":
        expected = queries.new_ones(len(queries))
        raster.integrate(**kwargs,alpha=expected,shs=view.sh)
    else:
        vacancy, valid = raster.evaluate_transmittance(**kwargs)
        assert valid.all()
        expected = 1 - vacancy.flatten()

    model = SimpleNamespace(means=view.means,quats=view.quats,scales=view.scales,
                            opacities=view.opacities,count=len(view.means),device=view.means.device)
    data = SimpleNamespace(train_indices=[0],frames=[SimpleNamespace(camera=camera)],
                           sample=lambda i,device: {"camera":camera,
                                "mask":view.means.new_ones(camera.height,camera.width,1)})
    cfg = methods.get(mode).default_config()
    pipeline = SimpleNamespace(model=model,method=SimpleNamespace(name=mode),data=data,config=cfg,gaussian_view=lambda:view)
    class Compared(Exception):
        pass

    def compare(points,cells,values,field,**kwargs):
        actual = torch.as_tensor(field(queries.cpu().numpy()),device="cuda")
        torch.testing.assert_close(actual,expected,atol=6e-4,rtol=3e-4)
        assert torch.equal(actual > .5,expected > .5)
        raise Compared
    monkeypatch.setattr(stochastic_mesh,"marching_tetrahedra",compare)
    with pytest.raises(Compared):
        stochastic_mesh.StochasticMesh().export(pipeline,None,cfg.export)
