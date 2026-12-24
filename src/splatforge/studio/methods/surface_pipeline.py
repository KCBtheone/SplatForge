"""Surface representations using the Studio optimizer, checkpoint and densifier."""

from pathlib import Path
from dataclasses import replace
import math

import torch

from ...mesh.io import write_gaussians
from ..model import GaussianScene
from ..densification import GaussianDensifier
from ...providers.torch.gaussian.reference import rotation_matrix
from ..pipeline import GaussianPipeline
from ..renderers import GaussianView


class PreviewQuadrics(GaussianScene):
    def __init__(self, points, colors, config, n_views):
        super().__init__(points, colors, config, n_views)
        # Two signed tangent axes allow elliptic and hyperbolic patches. A
        # shallow initial cap gives the depth data leverage over curvature.
        with torch.no_grad():
            self.params["log_scales"][:, 2] -= 2.0
        self.params["axis_sign"] = torch.nn.Parameter(torch.ones_like(points))

    def parameter_groups(self, config):
        groups = super().parameter_groups(config)
        groups.append(
            {
                "name": "axis_sign",
                "lr": config.scales_lr,
                "params": [self.params["axis_sign"]],
            }
        )
        return groups

    @property
    def signed_scales(self):
        return self.params["log_scales"].exp() * self.params["axis_sign"].tanh()


class Quadrics(PreviewQuadrics):
    def __init__(self, points, colors, config, n_views):
        GaussianScene.__init__(self, points, colors, config, n_views)
        raw = self.params["log_scales"]
        with torch.no_grad():
            raw.clamp_(min=math.log(math.sqrt(1e-7) * config.initial_scale))
            raw[:, 2] = math.log(1e-4)
            raw.sub_(math.log(math.tanh(1.)))
            self.params["quats"].uniform_(0., 1.)
        self.params["axis_sign"] = torch.nn.Parameter(torch.ones_like(points))

    @property
    def scales(self):
        return self.signed_scales.abs()


class StochasticGaussians(GaussianScene):
    """Two per-view exposure parameters for the GGGS DTU recipe."""

    def __init__(self, points, colors, config, n_views):
        super().__init__(points, colors, config, n_views)
        self.appearance = torch.nn.Parameter(points.new_zeros((n_views, 2)))

    def compensate(self, image, view_index):
        log_gain, offset = self.appearance[view_index].unbind()
        return image * log_gain.exp() + offset

    def parameter_groups(self, train_config):
        groups = super().parameter_groups(train_config)
        for group in groups:
            if group["name"] == "sh_rest":
                group["lr"] = .00011
        return groups


class SurfaceDensifier(GaussianDensifier):
    def split_children(self, model, split):
        parents = split.repeat(2)
        local = torch.randn_like(model.means[parents]) * model.scales[parents]
        offset = (rotation_matrix(model.quats[parents]) @ local[..., None]).squeeze(-1)
        return parents, model.means[parents] + offset, model.params["log_scales"][parents] - math.log(1.6)


class GaussianDisks(GaussianScene):
    """Oriented disks have two trainable tangent widths."""

    def __init__(self, points, colors, config, n_views):
        super().__init__(points, colors, config, n_views)
        widths = self.params["log_scales"].detach()[:, :2].clone()
        widths.clamp_(min=math.log(math.sqrt(1e-7) * config.initial_scale))
        self.params["log_scales"] = torch.nn.Parameter(widths)
        with torch.no_grad():
            self.params["quats"].uniform_()

    @property
    def scales(self):
        widths = self.params["log_scales"].exp()
        return torch.nn.functional.pad(widths, (0, 1))


@torch.no_grad()
def _patch_edit(p, opt, step, out):
    d = p.config.densify
    if p.config.method in ("sof", "gggs"):
        stochastic = p.config.method == "gggs"
        if d.enabled and step < d.stop:
            p.after_backward(out)
            if step > d.start and step % d.interval == 0:
                p.densifier.grow(p.model, opt, step)
                p.refresh_filter()
            white = tuple(p.config.render.background) == (1., 1., 1.)
            if (white and step == d.start) or (d.reset_opacity_every and step % d.reset_opacity_every == 0):
                if stochastic:
                    from .stochastic_filter import reset_peak

                    reset_peak(p.model, p.filter_sigma, opt, "gggs")
                    p.model.params["opacity_logits"].grad = None
                else:
                    p.densifier.reset_opacity(p.model, opt, p.filter_sigma)
        elif d.stop < step < 29900 and step % 100 == 0:
            p.refresh_filter()
        return
    if not d.enabled or step >= d.stop:
        return
    p.after_backward(out)
    if step > d.start and step % d.interval == 0:
        p.densifier.after_step(step, p.model, opt)
    white_start = tuple(p.config.render.background) == (1., 1., 1.) and step == d.start
    if white_start or (d.reset_opacity_every > 0 and step % d.reset_opacity_every == 0):
        opacity = p.model.params["opacity_logits"]
        opacity.clamp_(max=math.log(.01 / .99))
        opacity.grad = None
        state = opt.state.get(opacity, {})
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key].zero_()


def _patch_update(context):
    """Replace the edited rows before Adam, so stale gradients never update children."""
    from ..step import StepResult

    p, opt, i = context.pipeline, context.optimizer, context.iteration
    p.model.train()
    opt.zero_grad(set_to_none=True)
    p.update_learning_rates(i, opt)
    loss, terms, out = p.training_loss(context.sample(), i)
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite surface loss")
    loss.backward()
    good = (context.check_gradients() if context.check_gradients else
            torch.stack([a.grad.isfinite().all() for a in p.parameters() if a.grad is not None]).all())
    if not good:
        raise FloatingPointError("non-finite surface gradient")
    context.begin_update()
    _patch_edit(p, opt, i + 1, out)
    if i + 1 < 30000:
        opt.step()
    return StepResult(loss.detach(), {name: value.detach() for name, value in terms.items()})


class SurfacePipeline(GaussianPipeline):
    def __init__(self, config, method):
        if method.name == "qgs":
            if config.render.behavior == "author":
                self.model_type = Quadrics
                self.densifier_type = SurfaceDensifier
            else:
                self.model_type = PreviewQuadrics
        elif method.name == "2dgs" and config.render.behavior == "author":
            self.model_type = GaussianDisks
            self.densifier_type = SurfaceDensifier
        elif method.name == "sof" and config.author_recipe:
            from ..gof_recipe import DTUDensifier

            self.densifier_type = DTUDensifier
        elif method.name == "gggs" and config.author_recipe:
            from .stochastic_filter import StochasticDensifier

            self.densifier_type = StochasticDensifier
            self.model_type = StochasticGaussians
        super().__init__(config, method)
        if method.name in ("2dgs", "qgs", "sof", "gggs") and config.author_recipe:
            method.training_step = _patch_update
            self.densifier.defer_opacity_reset = True
        self.filter_sigma = None
        stochastic_filter = method.name in ("gggs", "sof") and config.render.behavior == "author" and config.render.filter_3d
        if stochastic_filter or method.name == "gof":
            self.densifier.defer_opacity_reset = True
            self.filter_cameras = []
            for index in self.data.train_indices:
                camera = self.data.frames[index].camera
                width = max(1, camera.width // config.data.downscale)
                height = max(1, camera.height // config.data.downscale)
                K = camera.K.to(self.model.means).clone()
                K[0] *= width / camera.width
                K[1] *= height / camera.height
                self.filter_cameras.append(replace(camera, width=width, height=height, K=K,
                                                   world_to_camera=camera.world_to_camera.to(K)))
            self.refresh_filter()
        if method.name in ("qgs", "2dgs") and config.render.behavior == "author":
            self.densifier.opacity_reset_max = .01

    def update_learning_rates(self, step, optimizer):
        # Studio counts completed updates; the paper trainers number the next
        # update from one when advancing SH degree and position annealing.
        shift = int(self.method.name == "gof" or self.config.render.behavior == "author")
        super().update_learning_rates(step + shift, optimizer)

    def gaussian_view(self):
        view = GaussianView.from_model(self.model)
        if self.filter_sigma is not None:
            from ...integrations.radegs_filter3d import convolve_fields

            view.scales, view.opacities = convolve_fields(view.scales, view.opacities, self.filter_sigma)
        if self.method.name == "qgs":
            view.signed_scales = self.model.signed_scales
            view.scales = view.signed_scales.abs()
        return view

    def refresh_filter(self):
        from .stochastic_filter import training_sigma

        self.filter_sigma = training_sigma(self.model.means, self.filter_cameras, self.method.name)

    def after_step(self, step, optimizer):
        previous = self.model.means
        super().after_step(step, optimizer)
        if self.filter_sigma is not None:
            d = self.config.densify
            changed = self.model.means is not previous
            scheduled = (d.enabled and d.start < step < d.stop and step % d.interval == 0)
            late = d.stop < step < self.config.train.steps - 100 and step % 100 == 0
            if changed or scheduled or late:
                self.refresh_filter()
            white_start = step == d.start and tuple(self.config.render.background) == (1., 1., 1.)
            periodic = d.reset_opacity_every > 0 and step % d.reset_opacity_every == 0
            if (self.method.name in ("sof", "gggs", "gof") and d.enabled and 0 < step < d.stop
                    and (white_start or periodic)):
                from .stochastic_filter import reset_peak

                reset_peak(self.model, self.filter_sigma, optimizer, self.method.name)

    def state_dict(self):
        state = super().state_dict()
        if self.filter_sigma is not None:
            state["filter_3d_sigma"] = self.filter_sigma
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        if self.filter_sigma is not None:
            sigma = state.get("filter_3d_sigma")
            if sigma is None or sigma.shape != (self.model.count,):
                raise ValueError("missing or mismatched stochastic 3D filter in checkpoint")
            if not torch.isfinite(sigma).all() or (sigma < 0).any():
                raise ValueError("invalid stochastic 3D filter width in checkpoint")
            self.filter_sigma = sigma.to(self.model.means)

    def _render(self, renderer, camera, **kwargs):
        view = self.gaussian_view()
        render_camera = camera
        if (self.method.name in ("2dgs", "gggs") or (self.method.name == "sof" and self.config.author_recipe)) and self.config.render.behavior == "author":
            from ..vcr_renderer import centred_intrinsic
            render_camera = replace(camera, K=centred_intrinsic(camera).to(camera.K))
        return renderer(view, render_camera, **kwargs).bind_inputs(camera, view.means)

    def save_representation(self, output):
        if self.filter_sigma is not None:
            path = Path(output) / "gaussians.ply"
            write_gaussians(path, self.model, filter_sigma=self.filter_sigma)
            return {"kind": "gaussians", "count": self.model.count, "path": str(path), "filter3d_baked": True}
        if self.method.name not in ("2dgs", "qgs"):
            return super().save_representation(output)
        path = Path(output) / "gaussians.ply"
        scales = self.model.params["log_scales"]
        if self.method.name == "2dgs":
            scales = scales[:, :2]
        else:
            scales = torch.cat((scales, self.model.params["axis_sign"]), -1)
        write_gaussians(path, self.model, scale_parameters=scales)
        return {"kind": self.method.name, "count": self.model.count, "path": str(path)}
