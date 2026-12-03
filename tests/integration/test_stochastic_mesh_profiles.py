import numpy as np
import pytest
import torch

from splatforge.mesh.tetrahedra import marching_tetrahedra
from splatforge.studio.demo import make_demo
from splatforge.studio.cameras import Camera
from splatforge.studio.methods.stochastic_mesh import StochasticMesh, largest_clusters, mesh_visibility, pivots
from splatforge.studio.methods.surface_splats import GGGS, SOF
from splatforge.studio.renderers import GaussianView


@pytest.mark.parametrize("method", [GGGS, SOF])
def test_pivots_include_boundary_and_low_opacity_seed(method):
    cfg = method.default_config()
    means = torch.tensor([[1.,2.,3.]])
    scales = torch.tensor([[1.,2.,3.]])
    view = GaussianView(means,torch.tensor([[1.,0.,0.,0.]]),scales,torch.tensor([.001]),
                        torch.zeros(1,1,3),0)
    xyz, radii, count = pivots(view, method.name, cfg.export)
    assert count == 1 and len(xyz) == (15 if method is GGGS else 9)
    torch.testing.assert_close(xyz[-1], means[0])
    boundary = (xyz[:-1] - means) / scales
    torch.testing.assert_close(boundary[:8].abs(),torch.full((8,3),1.5 if method is GGGS else 3.33))
    if method is GGGS:
        torch.testing.assert_close(boundary[8:11],torch.eye(3)*3)
        torch.testing.assert_close(boundary[11:],-torch.eye(3)*3)
    torch.testing.assert_close(radii,torch.full_like(radii,3 * cfg.export.tetra_extent))


def test_long_crossing_edge_only_removes_faces_using_it():
    points = np.array([[0.,0.,0.],[0.,0.,1.],[1.,0.,0.],[0.,1.,1.]])
    field = lambda xyz: .5 - xyz[:,0] - xyz[:,1]
    args = (points,np.array([[0,1,2,3]]),field(points),field)
    vertices, raw = marching_tetrahedra(*args)
    _, retained = marching_tetrahedra(*args,edge_scales=np.array([.2,2.,.5,2.]))
    assert len(raw) == 2 and len(retained) == 1
    crossing = np.linalg.norm(vertices - [.5,0.,0.],axis=1).argmin()
    assert crossing not in retained


def test_sof_seed_frustum_and_integrator_use_distinct_boundaries():
    camera = Camera(torch.eye(3),torch.eye(4),10,10)
    xyz = torch.tensor([[0.,0.,.15],[4.5,0.,1.],[0.,0.,5.]])
    assert mesh_visibility(xyz,camera,"sof",.02,2.)[1].tolist() == [True,False,False]
    assert mesh_visibility(xyz,camera,"sof",.02,2.,integration=True)[1].tolist() == [False,True,True]


def test_mesh_clusters_respect_face_threshold_and_largest_size_ties():
    meshes, triangles, offset = [], [], 0
    for group, n in enumerate((50, 49, 50)):
        phi = 2*np.pi*np.arange(n)/n
        points = np.vstack(([0.,0.,0.],np.column_stack((np.cos(phi),np.sin(phi),np.zeros(n)))))
        meshes.append(points + np.array([3.*group,0.,0.]))
        triangles.append(offset + np.column_stack((np.zeros(n,int),np.arange(n)+1,np.roll(np.arange(n),-1)+1)))
        offset += len(points)
    v, f = largest_clusters(np.concatenate(meshes),np.concatenate(triangles),50)
    assert len(f) == 100 and len(v) == 102
    assert not ((v[:,0] > 1.5) & (v[:,0] < 4.5)).any()


@pytest.mark.parametrize("method", [GGGS, SOF])
def test_fresh_mesh_profile_exports_visible_sphere(tmp_path, method):
    cfg = method.default_config()
    cfg.train.device = "cpu"
    cfg.model.opacity = .91
    cfg.data.source = str(make_demo(tmp_path / "sphere",width=24,height=24,points=40,views=3))
    pipeline = method.make_pipeline(cfg)
    result = StochasticMesh().export(pipeline,tmp_path / "mesh.ply",cfg.export)
    assert result["faces"] >= (50 if method is GGGS else 1)
    assert result["vertices"] and result["seed_gaussians"] == 40
