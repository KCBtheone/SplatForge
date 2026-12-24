"""AmbiSuR scan24 patch cost and true plane VJP at the 7x7 boundary."""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from splatforge.providers.torch.gaussian.ambisur_patch import fused_plane_match
from splatforge.studio.ambisur_recipe import AuthorPipeline, patch_penalty, plane_match
from splatforge.studio.cameras import Camera
from splatforge.studio.config import load_config
from splatforge.studio.trainer import Trainer, check_resume_configuration


class AmbiSuRPatchTests(unittest.TestCase):
    def test_interleaved_camera_order_survives_resume(self):
        base = ["data.source=fixture", "render.backend=cuda-ambisur-shared", "author_recipe=true"]
        cfg = load_config(method="ambisur", overrides=base + ["ambisur_camera_sampling=author"])
        prior = cfg.to_dict()
        prior.pop("ambisur_camera_sampling")
        with self.assertRaisesRegex(ValueError, "resume configuration"):
            check_resume_configuration(cfg, prior)
        check_resume_configuration(load_config(method="ambisur", overrides=base), prior)
        trainer = Trainer.__new__(Trainer)
        trainer.config = cfg
        views = [2, 8, 5, 9, 1]
        trainer.pipeline = SimpleNamespace(data=SimpleNamespace(train_indices=views))
        trainer.order, trainer.order_offset = [], 0
        rng, reference = random.Random(42), random.Random(42)
        with patch("splatforge.studio.trainer.random", rng):
            for _ in range(2):
                remaining = views.copy()
                while remaining:
                    if len(remaining) == 3:
                        order, offset, state = trainer.order.copy(), trainer.order_offset, rng.getstate()
                        trainer = SimpleNamespace(config=cfg, pipeline=trainer.pipeline,
                                                  order=order, order_offset=offset)
                        rng.seed(7)
                        rng.setstate(state)
                    self.assertEqual(Trainer.sample_index(trainer),
                                     remaining.pop(reference.randrange(len(remaining))))
                    trainer.order_offset += 1
                    self.assertEqual(rng.choice(views), reference.choice(views))

    def test_covariance_three_output_adjoint(self):
        from splatforge.gaussian import SurfaceOperators
        from splatforge.providers.torch.gaussian.ambisur_covariance import project_covariance
        from splatforge.providers.torch.gaussian.reference import rotation_matrix

        device = "cuda" if torch.cuda.is_available() else "cpu"
        rng = torch.Generator(device=device).manual_seed(218)

        def random(*shape):
            return torch.rand(*shape, generator=rng, device=device) - .5

        n = 513
        quats = random(n, 4).requires_grad_()
        scales = (.6 + random(n, 3)).requires_grad_()
        j = random(n, 2, 3).requires_grad_()
        r = rotation_matrix(random(1, 4))[0]
        ops = SurfaceOperators()
        cotangents = (random(n, 3, 3), random(n, 3, 3), random(n, 2, 2))
        cov = ops("gaussian.covariance@1", quats, scales)
        camera = r @ cov @ r.T
        left = j @ camera
        outputs = (cov, camera, left @ j.transpose(1, 2))
        expected = torch.autograd.grad(outputs, (quats, scales, j), cotangents)
        if device == "cuda":
            projected = project_covariance(quats, scales, r, j, ops)
            for value, ref in zip(projected, outputs):
                torch.testing.assert_close(value, ref, atol=2e-5, rtol=1e-4)
            actual = torch.autograd.grad(projected, (quats, scales, j), cotangents)
        else:
            with self.assertRaisesRegex(ValueError, "CUDA"):
                project_covariance(quats, scales, r, j, ops)
            gw, gc, gs = cotangents
            dl = gs @ j
            dj = gs.transpose(1, 2) @ left + dl @ camera.transpose(1, 2)
            dc = gc + j.transpose(1, 2) @ dl
            dw = gw + r.T @ (dc @ r)
            axes = rotation_matrix(quats)
            weighted = axes * scales.square().unsqueeze(1)
            dq, ds = torch.autograd.grad((axes, weighted), (quats, scales),
                                         (dw.transpose(1, 2) @ weighted, dw @ axes))
            actual = dq, ds, dj
        for value, ref in zip(actual, expected):
            torch.testing.assert_close(value, ref, atol=2e-5, rtol=1e-4)

    def test_training_camera_preserves_sampler_and_reuses_resized_intrinsics(self):
        pipeline = AuthorPipeline.__new__(AuthorPipeline)
        pipeline._training_cameras = {}
        pipeline.model = SimpleNamespace(device="cpu")
        k = torch.tensor([[371., 0., 191.5], [0., 368., 125.5], [0., 0., 1.]])
        pose = torch.eye(4)
        pose[0, 3] = .3
        frame = {"camera": Camera(k, pose, 383, 251), "index": 5, "image": torch.ones(1)}
        pipeline.data = SimpleNamespace(sample=Mock(return_value=frame))
        cfg = SimpleNamespace(method="ambisur", author_recipe=True, train=SimpleNamespace(device="cpu"))
        trainer = SimpleNamespace(pipeline=pipeline, config=cfg, sample_index=Mock(return_value=5))
        sample = Trainer._sample(trainer)
        self.assertEqual(set(sample), {"index", "camera"})
        self.assertEqual(sample["index"], 5)
        camera = sample["camera"]
        self.assertEqual((camera.width, camera.height), (383, 251))
        torch.testing.assert_close(camera.K, k)
        torch.testing.assert_close(camera.world_to_camera, pose)
        self.assertIs(camera, pipeline.training_camera(5))
        trainer.sample_index.assert_called_once_with()
        pipeline.data.sample.assert_called_once_with(5)
        cfg.author_recipe = False
        self.assertIs(Trainer._sample(trainer), frame)
        pipeline.data.sample.assert_called_with(5, "cpu")

    def test_analytic_patch_adjoint(self):
        rng = torch.Generator().manual_seed(10)
        x = torch.rand(39, 49, generator=rng)
        x[1] = 0.
        y = torch.rand(39, 49, generator=rng, requires_grad=True)
        a, b = x - x.mean(1, keepdim=True), y - y.mean(1, keepdim=True)
        q = (a*b).sum(1, keepdim=True)
        u = a.square().sum(1, keepdim=True)
        den = u*b.square().sum(1, keepdim=True) + 1e-8
        db = (-2*q/den)*a + (2*(q.square()/den)/den*u)*b
        expected = db - db.mean(1, keepdim=True)
        grad, = torch.autograd.grad(patch_penalty(x, y).sum(), (y,))
        torch.testing.assert_close(grad, expected, atol=2e-5, rtol=1e-4)

    def test_patch_activation_is_explicit(self):
        base = ["data.source=fixture", "render.backend=cuda-ambisur-shared", "author_recipe=true"]
        default = load_config(method="ambisur", overrides=base)
        prior = default.to_dict()
        prior.pop("fused_patch_match")
        check_resume_configuration(default, prior)
        self.assertFalse(default.fused_patch_match)
        cfg = load_config(method="ambisur", overrides=base + ["fused_patch_match=true"])
        self.assertTrue(cfg.fused_patch_match)
        with self.assertRaisesRegex(ValueError, "7x7"):
            load_config(method="ambisur", overrides=base + ["fused_patch_match=true", "loss.patch_radius=1"])
        with self.assertRaisesRegex(ValueError, "author recipe"):
            load_config(method="ambisur", overrides=["data.source=fixture", "fused_patch_match=true"])
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            fused_plane_match(None, torch.ones(1, 3), None, None, None, None, None, None, 3)

    def test_known_vertical_displacement(self):
        # At depth two, translation by 2 / fy moves a patch by two full-size pixels.
        k = torch.tensor([[72., 0., 26.5], [0., 73., 21.5], [0., 0., 1.]])
        pose = torch.eye(4)
        pose[1, 3] = 2. / k[1, 1]
        ref = torch.rand(86, 106, generator=torch.Generator().manual_seed(168))
        args = (torch.tensor([[25., 20.]]), torch.tensor([[0., 0., -1.]]),
                torch.tensor([[2.]]), ref, ref.roll(2, dims=0), pose, k, k)
        self.assertLess(float(plane_match(*args, 3).item()), 2e-5)
        if torch.cuda.is_available():
            self.assertLess(float(fused_plane_match(*(t.cuda() for t in args), 3).item()), 2e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_real_plane_derivative_and_edge_samples(self):
        rng = torch.Generator(device="cuda").manual_seed(786)
        def random(*shape):
            return torch.rand(*shape, device="cuda", generator=rng)

        k = torch.tensor([[72., 0., 26.5], [0., 73., 21.5], [0., 0., 1.]], device="cuda")
        k2 = k.clone()
        k2[0, 0] = 71.
        transform = torch.eye(4, device="cuda")
        transform[:3, 3] = torch.tensor([.06, -.03, .012], device="cuda")
        transform[:2, :2] = torch.tensor([[.9992, -.03999], [.03999, .9992]], device="cuda")
        n = 257
        centers = (random(n, 2) * k.new_tensor([53., 43.])).floor()
        centers[:4] = k.new_tensor([[0., 0.], [52., 42.], [0., 42.], [52., 0.]])
        normals = random(n, 3)*.15 - .075
        normals[:, 2] -= 1.
        distance = 1.5 + random(n, 1)
        weights = random(n) - .5
        reference, neighbor = random(86, 106), random(86, 106)

        def run(fn, left, right):
            normal = normals.detach().clone().requires_grad_()
            d = distance.detach().clone().requires_grad_()
            values = fn(centers, normal, d, left, right, transform, k, k2, 3)
            gradients = torch.autograd.grad(values, (normal, d), grad_outputs=weights)
            return (values.detach(), *gradients)

        for first, second in [(reference, neighbor), (torch.zeros_like(reference), neighbor)]:
            expected = run(plane_match, first, second)
            actual = run(fused_plane_match, first, second)
            for value, correct in zip(actual, expected):
                torch.testing.assert_close(value, correct, atol=2e-5, rtol=1e-4)
            if first is reference:
                self.assertGreater(float(actual[1].abs().sum()), .01)
                self.assertGreater(float(actual[2].abs().sum()), .01)
