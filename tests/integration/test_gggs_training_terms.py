from types import SimpleNamespace

import torch

from splatforge.studio.cameras import Camera
from splatforge.studio.methods.surface_splats import GGGS
from splatforge.studio.multiview import multiview_losses


def test_gggs_integer_depth_planes_missing_neighbors_and_full_image_reduction():
    cfg = GGGS.default_config()
    method = GGGS(cfg)
    h, w = 7, 9
    K = torch.tensor([[5., 0., 3.4], [0., 6., 3.1], [0., 0., 1.]], dtype=torch.float64)
    camera = Camera(K, torch.eye(4, dtype=K.dtype), w, h)
    y, x = torch.meshgrid(torch.arange(h, dtype=K.dtype), torch.arange(w, dtype=K.dtype), indexing="ij")
    plane = K.new_tensor([.35, -.27, 1.])
    depth = 2 / (1 + plane[0] * (x - (w-1)/2) / K[0, 0] + plane[1] * (y - (h-1)/2) / K[1, 1])
    depth[3, 4] = 0
    depth.requires_grad_()
    rendered = K.new_tensor([.2, .1, -.7]).expand(h, w, 3).clone().requires_grad_()
    result = SimpleNamespace(depth=depth[..., None], normals=rendered, distortion_l2=torch.zeros_like(depth))
    sample = {"camera": camera, "mask": torch.zeros_like(depth[..., None])}
    assert method.regularization(None, sample, result, 6998) == {}
    loss = method.regularization(None, sample, result, 6999)["surface_normal_consistency"]
    valid = torch.zeros(h, w, dtype=torch.bool)
    valid[1:-1, 1:-1] = True
    valid[2:5, 4] = False
    valid[3, 3:6] = False
    unit = plane / plane.norm()
    expected = cfg.loss.normal * ((1 + (rendered * unit).sum(-1)) * valid).mean()
    torch.testing.assert_close(loss, expected)
    depth_vjp, normal_vjp = torch.autograd.grad(loss, (depth, rendered))
    torch.testing.assert_close(normal_vjp, torch.autograd.grad(expected, rendered)[0])
    assert torch.isfinite(depth_vjp).all() and depth_vjp.abs().max() > 0


def test_gggs_neighbor_selection_uses_angle_and_author_iteration(monkeypatch):
    cfg = GGGS.default_config()
    t = torch.eye(4)
    K = torch.eye(3)
    poses = []
    for distance in (0., .04, .08, 2., .12):
        pose = t.clone()
        pose[0, 3] = -distance
        poses.append(Camera(K, pose, 3, 3))
    poses[1].world_to_camera[1:3, 1:3].neg_()  # Nearest by distance faces the opposite way.
    calls = []
    class Sampled(Exception):
        pass

    def sample(index, device):
        calls.append(index)
        raise Sampled

    import pytest

    data = SimpleNamespace(train_indices=[0, 1, 2, 3, 4], frames=[SimpleNamespace(camera=c) for c in poses],
                           sample=sample)
    pipe = SimpleNamespace(config=cfg, data=data, model=SimpleNamespace(device="cpu"))
    monkeypatch.setattr("splatforge.studio.gggs_multiview.random.choice", lambda candidates: candidates[-1])
    reference = {"index": 0, "camera": poses[0]}
    assert multiview_losses(pipe, reference, None, 6998) == {}
    with pytest.raises(Sampled):
        multiview_losses(pipe, reference, None, 6999)
    assert calls == [4]
