"""GOF's DTU training recipe, selected explicitly by the GOF Studio method."""

import math
import random

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch import nn

from ..providers.torch.gaussian.gof_raster import filtered
from ..providers.torch.gaussian.reference import pixel_rays, rotation_matrix
from .cameras import Camera
from .densification import GaussianDensifier
from .pipeline import GaussianPipeline
from .step import StepResult


class Appearance(nn.Module):
    """Per-view color correction used only in the cropped L1 term."""

    def __init__(self, views):
        super().__init__()
        layers = [nn.Conv2d(67, 256, 3, padding=1), nn.ReLU()]
        for out in (128, 64, 32, 16):
            layers.extend([nn.PixelShuffle(2), nn.Conv2d(out // 2, out, 3, padding=1), nn.ReLU()])
        self.map = nn.Sequential(
            *layers, nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 3, 3, padding=1),
            nn.Sigmoid(),
        )
        self.code = nn.Parameter(torch.randn(views, 64) * 1.e-4)

    def forward(self, image, target, index):
        h, w = image.shape[:2]
        dh, dw = h // 32, w // 32
        if not dh or not dw:
            raise ValueError("GOF appearance correction needs at least 32x32 pixels")
        y, x = (h % 32) // 2, (w % 32) // 2
        roi = (slice(y, y + 32 * dh), slice(x, x + 32 * dw))
        crop = image[roi].permute(2, 0, 1).unsqueeze(0)
        low = F.interpolate(crop, size=(dh, dw), mode="bilinear", align_corners=True)
        code = self.code[index].view(1, -1, 1, 1).expand(1, -1, dh, dw)
        gain = self.map(torch.cat((low, code), dim=1))
        return F.l1_loss((gain * crop)[0].permute(1, 2, 0), target[roi])


def ssim_penalty(image, target, kernel):
    # Full image with a Gaussian window, independent of learned appearance.
    a, b = (v.permute(2, 0, 1)[None] for v in (image, target))
    terms = torch.cat((a, b, a*a, b*b, a*b), 0).contiguous()
    u, v, aa, bb, ab = F.conv2d(terms, kernel, padding=5, groups=3).unbind(0)
    luminance = (2*u*v + .01**2) / (u.square() + v.square() + .01**2)
    contrast = (2*(ab-u*v) + .03**2) / (aa-u.square()+bb-v.square() + .03**2)
    return 1 - (luminance * contrast).mean()


def surface_penalty(output, rays):
    # Camera coordinates suffice since both normals rotate together.
    xyz = output.median_depth * rays
    down = xyz[2:, 1:-1] - xyz[:-2, 1:-1]
    right = xyz[1:-1, 2:] - xyz[1:-1, :-2]
    surface = F.normalize(torch.linalg.cross(down, right), dim=-1)
    inner = (surface * output.normals[1:-1, 1:-1]).sum()
    return 1 - inner / (xyz.shape[0] * xyz.shape[1])


@torch.no_grad()
def sampling_sigma(points, cameras):
    depth = points.new_full((len(points),), float("inf"))
    focals = []
    for camera in cameras:
        local = points @ camera.world_to_camera[:3, :3].T + camera.world_to_camera[:3, 3]
        x, y, z = local.unbind(-1)
        fx, fy = camera.K[0, 0], camera.K[1, 1]
        seen = ((z > .2) & (x.abs() * fx <= .65 * camera.width * z)
                & (y.abs() * fy <= .65 * camera.height * z))
        depth = torch.where(seen, torch.minimum(depth, z), depth)
        focals.append(fx)
    valid = depth.isfinite()
    farthest = torch.where(valid, depth, 0.).amax()
    if not farthest > 0:
        raise ValueError("GOF training has no in-frustum Gaussian")
    return torch.where(valid, depth, farthest) * math.sqrt(.2) / torch.stack(focals).amax()


class DTUDensifier(GaussianDensifier):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.absolute = torch.zeros_like(self.gradient)

    def state_dict(self):
        return {**super().state_dict(), "absolute": self.absolute}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.absolute = state["absolute"].to(self.gradient.device)
        if self.absolute.shape != self.gradient.shape:
            raise ValueError("GOF checkpoint absolute gradient layout mismatch")

    @torch.no_grad()
    def observe(self, output, model):
        if output.gaussian_rows is not model.means:
            raise ValueError("Stale GOF population")
        votes = output.projected_means.gof_statistics
        seen = output.projected_radii > 0
        self.gradient.add_(torch.linalg.vector_norm(votes[:, :2], dim=1) * seen)
        self.absolute.add_(votes[:, 2] * seen)
        self.observations.add_(seen)

    @torch.no_grad()
    def grow(self, model, optimizer, step):
        cfg = self.config
        denom = self.observations.clamp_min(1)
        ordinary = self.gradient / denom >= cfg.gradient_threshold
        absolute = self.absolute / denom
        cut = torch.quantile(absolute, 1 - ordinary.float().mean())
        selected = ordinary | (absolute >= cut)
        scales = model.scales
        large = scales.amax(1) > cfg.grow_scale_fraction * self.extent
        clone = torch.where(selected & ~large)[0]
        split = torch.where(selected & large)[0].repeat(2)
        parent = torch.cat((clone, split))
        size = scales[parent]
        # The author samples both cloned and split positions. Only split
        # children shrink and only their original parents disappear.
        noise = torch.normal(torch.zeros_like(size), size)
        delta = (rotation_matrix(model.quats[parent]) @ noise.unsqueeze(2)).squeeze(2)
        xyz = model.means[parent] + delta
        size[len(clone):] /= 1.6
        live = model.opacities >= cfg.prune_opacity
        keep = live & ~(large & selected)
        child = live[parent]
        if step > cfg.reset_opacity_every:
            max_scale = cfg.prune_scale_fraction * self.extent
            keep &= scales.amax(1) <= max_scale
            child &= size.amax(1) <= max_scale
        # As in GOF, the screen-radius history starts over on population
        # replacement; the world scale bound applies to the new children.
        survivors, births = torch.where(keep)[0], parent[child]
        if len(survivors) + len(births) == 0:
            raise FloatingPointError("GOF density update removed all points")
        self._replace(model, optimizer, survivors, births,
                      child_means=xyz[child], child_log_scales=size[child].log())
        self.absolute = torch.zeros_like(self.gradient)

    @torch.no_grad()
    def reset_opacity(self, model, optimizer, sigma):
        param = model.params["opacity_logits"]
        _, attenuation = filtered(model.scales, torch.ones_like(param), sigma)
        # Invert the low-pass attenuation only where the cap is active.
        cap = (.01 / attenuation).clamp_max(1.)
        param.copy_(torch.minimum(param, cap.logit()))
        param.grad = None
        state = optimizer.state.get(param, {})
        for k in ("exp_avg", "exp_avg_sq"):
            if k in state:
                state[k].zero_()


def camera_draws(deck, rng):
    """Draw one full cycle from the fixed initial camera permutation."""
    remaining = list(deck)
    order = []
    while remaining:
        order.append(remaining.pop(rng.randrange(len(remaining))))
        # The training entry draws its resolution coin even at one scale.
        rng.random()
    return order


class DTUPipeline(GaussianPipeline):
    densifier_type = DTUDensifier

    def __init__(self, config, method):
        super().__init__(config, method)
        self.renderer.author_scale_gradient = config.gof_scale_gradient == "author"
        self.renderer.quadratic = config.gof_ray_form == "quadratic"
        device = self.model.device
        if config.gof_profile == "dtu":
            self.model.mapping = Appearance(len(self.data.frames)).to(device)
        with torch.no_grad():
            self.model.params["log_scales"].clamp_min_(.5 * math.log(1.e-7))
        self.views = {}
        for i in self.data.train_indices:
            frame = self.data.frames[i]
            orig = frame.camera
            w, h = (round(v/config.data.downscale) for v in (orig.width, orig.height))
            k = orig.K.clone()
            k[0, 0] *= w / orig.width
            k[1, 1] *= h / orig.height
            k[0, 2], k[1, 2] = w / 2, h / 2
            camera = Camera(k, orig.world_to_camera, w, h, orig.name).to(device)
            with Image.open(frame.image) as raw:
                if raw.size != (orig.width, orig.height):
                    raise ValueError("GOF camera resolution differs from input image")
                # Resize RGB before any compositing. The DTU alpha channel
                # is deliberately not multiplied into the training image.
                rgb = np.array(raw.convert("RGB").resize((w, h), Image.Resampling.BICUBIC))
            self.views[i] = dict(index=i, camera=camera,
                                 image=torch.as_tensor(rgb, device=device).float().div_(255))
        self.cameras = [item["camera"] for item in self.views.values()]
        if config.gof_camera_sampling == "author":
            self.camera_rng = random.Random(config.train.seed)
            self.camera_deck = sorted(self.views, key=lambda i: self.views[i]["camera"].name)
            self.camera_rng.shuffle(self.camera_deck)
        self.refresh_filter()
        self.rays = {}
        v = torch.arange(-5, 6, device=device, dtype=torch.float32)
        weights = torch.softmax(-.5 * (v / 1.5).square(), dim=0)
        self.window = torch.outer(weights, weights).expand(3, 1, 11, 11).contiguous()

    def training_view(self, index):
        return self.views[index]

    def camera_cycle(self):
        return camera_draws(self.camera_deck, self.camera_rng)

    def refresh_filter(self):
        self.renderer.sigma = sampling_sigma(self.model.means, self.cameras)

    def state_dict(self):
        state = {**super().state_dict(), "sampling_sigma": self.renderer.sigma}
        if self.config.gof_camera_sampling == "author":
            # The trainer persists the current cycle and its offset. This
            # generator resumes at the start of the next full cycle.
            state["gof_camera_rng"] = self.camera_rng.getstate()
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.renderer.sigma = state["sampling_sigma"].to(self.model.device)
        if self.config.gof_camera_sampling == "author":
            self.camera_rng.setstate(state["gof_camera_rng"])
        if self.renderer.sigma.shape != (self.model.count,):
            raise ValueError("Mismatched GOF sampling filter")

    def parameter_groups(self):
        if self.config.gof_profile == "train-defaults":
            return super().parameter_groups()
        mapping = self.model.mapping
        return super().parameter_groups() + [
            {"name": "embedding", "params": [mapping.code], "lr": .001},
            {"name": "mapping", "params": list(mapping.map.parameters()), "lr": .001},
        ]

    def training_loss(self, sample, step):
        i, camera, target = sample["index"], sample["camera"], sample["image"]
        out = self.render(camera)
        cfg = self.config.loss
        if self.config.gof_profile == "dtu":
            terms = {"appearance_l1": (1-cfg.ssim) * self.model.mapping(out.rgb, target, i)}
        else:
            terms = {"l1": (1-cfg.ssim) * F.l1_loss(out.rgb, target)}
        terms["ssim"] = cfg.ssim * ssim_penalty(out.rgb, target, self.window)
        if step >= cfg.geometric_start:
            if i not in self.rays:
                self.rays[i] = pixel_rays(camera.K, width=camera.width, height=camera.height)
            terms["distortion"] = cfg.depth_distortion * out.distortion_l2.mean()
            terms["normal"] = cfg.normal * surface_penalty(out, self.rays[i])
        return sum(terms.values()), terms, out


def update(context):
    p, opt = context.pipeline, context.optimizer
    current = context.iteration + 1
    opt.zero_grad(set_to_none=True)
    p.model.train()
    p.update_learning_rates(current, opt)
    loss, terms, out = p.training_loss(context.sample(), current)
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite GOF loss")
    loss.backward()
    if context.check_gradients is not None:
        good = context.check_gradients()
    else:
        good = torch.stack([x.grad.isfinite().all() for x in p.parameters() if x.grad is not None]).all()
    if not good:
        raise FloatingPointError("non-finite GOF gradients")
    context.begin_update()
    cfg = p.config.densify
    if cfg.enabled and current < cfg.stop:
        p.after_backward(out)
        if current > cfg.start and current % cfg.interval == 0:
            p.densifier.grow(p.model, opt, current)
            p.refresh_filter()
        if cfg.reset_opacity_every and current % cfg.reset_opacity_every == 0:
            p.densifier.reset_opacity(p.model, opt, p.renderer.sigma)
    if cfg.stop < current < 29900 and current % 100 == 0:
        p.refresh_filter()
    if current < 30000:
        opt.step()
    return StepResult(loss.detach(), {k: v.detach() for k, v in terms.items()})
