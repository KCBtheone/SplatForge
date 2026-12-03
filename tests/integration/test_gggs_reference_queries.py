"""Run against the GGGS CUDA package when that reference environment is active."""
import os

import pytest
import torch
import torch.nn.functional as F

from splatforge.studio.cameras import Camera
from splatforge.studio.renderers import GaussianView
from splatforge.studio.gggs_multiview import patch_correlation, sample_solid


pytestmark = pytest.mark.skipif(os.environ.get("SPLATFORGE_REFERENCE_METHOD") != "gggs",
                                reason="requires the GGGS CUDA reference")


def camera():
    K = torch.tensor([[27., 0., 16.5], [0., 29., 13.5], [0., 0., 1.]], device="cuda")
    return Camera(K, torch.eye(4, device="cuda"), 33, 27)


def test_gggs_author_continuous_query_forward_and_vjp():
    import diff_gaussian_rasterization as ext
    cam = camera()
    K = cam.K
    projection = K.new_tensor([[2*27/33,0,0,0],[0,2*29/27,0,0],[0,0,100/99.99,-1/99.99],[0,0,1,0]]).T.contiguous()
    raster = ext.GaussianRasterizer(ext.GaussianRasterizationSettings(
        27, 33, 33/54, 27/58, 0., K.new_zeros(3), 1., cam.world_to_camera, projection,
        0, 0, cam.origin, False, True, False))
    pts = K.new_tensor([[.017,-.053,1.85], [.06,.094,2.09], [.1,-.011,1.96],
                        [.8,.32,1.7], [0.,0.,-.2], [1.31,.06,2.02]]).requires_grad_()
    means = K.new_tensor([[-.021,-.013,1.91],[.1,.1,2.15]]).requires_grad_()
    widths = K.new_tensor([[.37,.31,.21],[.33,.16,.27]]).requires_grad_()
    quats = K.new_tensor([[.98,.12,.15,-.03],[1.,-.08,.09,.01]]).requires_grad_()
    opacity = K.new_tensor([.82,.77]).requires_grad_()
    real, keep = raster.sample_depth(pts, means, opacity[:,None], widths, F.normalize(quats,dim=-1))
    view = GaussianView(means, quats, widths, opacity, K.new_zeros(2,1,3), 0)
    own, active = sample_solid(view, cam, pts, 128)
    assert torch.equal(keep.flatten(), active) and active[:3].all() and not active[-3:].any()
    torch.testing.assert_close(own, real, atol=8e-4, rtol=3e-4)
    inputs = (pts, means, widths, quats, opacity)
    seed = torch.linspace(-.8,.6,own.numel(),device=own.device).reshape_as(own)
    for label, reference, actual in zip(("query","means","scales","rotation","opacity"),
                                       torch.autograd.grad(real,inputs,seed),torch.autograd.grad(own,inputs,seed)):
        torch.testing.assert_close(actual,reference,atol=3e-3,rtol=4e-3,msg=lambda msg:f"{label} {msg}")


def test_gggs_author_half_pixel_patch_forward_and_vjp():
    import warp_patch_ncc
    cam = camera()
    K = cam.K
    image = torch.sin(torch.arange(27*33,device="cuda").float().reshape(27,33)*.13) * .4 + .5
    target = image.roll(1,dims=1)
    normals = K.new_tensor([[.15,.22,-.9],[.41,-.03,-.86],[.05,.09,-1.]]).requires_grad_()
    depth = K.new_tensor([2.,2.5,1.8]).requires_grad_()
    coords = K.new_tensor([[13.,11.],[18.,17.],[0.,0.]])
    pose = torch.eye(4,device="cuda")
    pose[:3,3] = K.new_tensor([-.12,.09,.03])
    reference, valid = warp_patch_ncc.warp_patch_ncc(
        depth, normals, coords.int(), pose[:3,:3].T, pose[:3,3], image, target, 27.,29.,16.,13.,
        27.,29.,16.,13.,False)
    own, keep = patch_correlation(depth,normals,coords,cam,cam,pose,image[...,None],target[...,None])
    assert torch.equal(keep,valid.flatten()) and keep.tolist()==[True,True,False]
    torch.testing.assert_close(own,reference.flatten(),atol=2e-4,rtol=2e-4)
    for x,y in zip(torch.autograd.grad(reference.sum(),(normals,depth)),torch.autograd.grad(own.sum(),(normals,depth))):
        torch.testing.assert_close(x,y,atol=7e-4,rtol=3e-3)
