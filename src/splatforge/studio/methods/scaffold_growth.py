"""Offset-level observation and voxel growth for the GSDF anchor representation."""

import math

import torch

from ..densification import GaussianDensifier


class ScaffoldGrowth(GaussianDensifier):
    def __init__(self, config, model, **kwargs):
        super().__init__(config, model, **kwargs)
        self.offset_gradient = self.gradient.new_zeros(model.count, model.offsets_per_anchor)
        self.offset_visits = torch.zeros_like(self.offset_gradient)
        self.positive_opacity = torch.zeros_like(self.gradient)

    def state_dict(self):
        return {**super().state_dict(), "offset_gradient": self.offset_gradient,
                "offset_visits": self.offset_visits, "positive_opacity": self.positive_opacity}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        for key in ("offset_gradient", "offset_visits", "positive_opacity"):
            setattr(self, key, state[key].to(self.gradient.device))

    @torch.no_grad()
    def observe_offsets(self, output):
        projected = output.projected_means
        grad = projected.absgrad if self.config.absolute_gradients else projected.grad
        if grad is None:
            return
        if self.config.gradient_space == "ndc":
            grad = grad * grad.new_tensor([output.rgb.shape[1] / 2, output.rgb.shape[0] / 2])
        seen = output.projected_radii > 0
        rows = output.offset_rows[seen]
        self.offset_gradient.view(-1).index_add_(0, rows, grad[seen].norm(dim=-1))
        self.offset_visits.view(-1).index_add_(0, rows, torch.ones_like(rows, dtype=grad.dtype))
        self.positive_opacity.index_add_(0, output.anchor_rows, output.offset_opacity)
        self.observations.add_(output.anchor_visible)

    def _new_anchors(self, model, scores, eligible, xyz):
        original = model.means.detach()
        occupied = original
        parents, centers, features, widths = [], [], [], []
        cfg = self.config
        for level, width in enumerate((0.016, 0.004, 0.001)):
            threshold = cfg.gradient_threshold * 2**level
            selected = eligible & (scores >= threshold)
            selected &= torch.rand_like(scores) > 0.5**(level + 1)
            if level and not centers:
                break
            slots = max(0, cfg.max_gaussians - len(occupied))
            if not slots or not selected.any():
                continue
            parent, offset = selected.nonzero(as_tuple=True)
            keys = (xyz[parent, offset] / width).round().long()
            unique, inv = keys.unique(dim=0, return_inverse=True)
            previous = (occupied / width).round().long()
            _, combined = torch.cat((previous, unique)).unique(dim=0, return_inverse=True)
            available = ~torch.isin(combined[len(previous):], combined[:len(previous)])
            take = available.nonzero().flatten()[:slots]
            if not len(take):
                continue
            latent = model.params["latent"][parent]
            pooled = latent.new_full((len(unique), latent.shape[1]), -torch.inf)
            pooled.scatter_reduce_(0, inv[:, None].expand_as(latent), latent, reduce="amax")
            first = parent.new_full((len(unique),), model.count)
            first.scatter_reduce_(0, inv, parent, reduce="amin")
            added = unique[take].to(xyz) * width
            occupied = torch.cat((occupied, added))
            centers.append(added)
            features.append(pooled[take])
            parents.append(first[take])
            widths.append(xyz.new_full(added.shape, math.log(width)))
        if not centers:
            return None
        return tuple(torch.cat(items) for items in (parents, centers, features, widths))

    @torch.no_grad()
    def adjust(self, model, optimizer, *, guided):
        cfg = self.config
        xyz = model.means[:, None] + model.params["offset_log_scales"].exp()[:, None] * model.params["offsets"]
        scores = self.offset_gradient / self.offset_visits.clamp_min(1)
        opacity = self.positive_opacity
        if guided:
            def proximity(points, outside):
                inside = ((points - model.center).abs() < model.radius).all(-1)
                result = points.new_full(inside.shape, outside)
                for chunk in inside.nonzero(as_tuple=True)[0].split(16384):
                    if len(chunk):
                        value = model.field(points[chunk])[0]
                        result[chunk] = (-value.square() / 0.01).exp()
                return result
            scores = scores + cfg.growing_weight * proximity(xyz.reshape(-1, 3), 0.0).reshape_as(scores)
            opacity = opacity - self.observations * (1 - proximity(model.means, 1.0))
        eligible = self.offset_visits > 0.4 * cfg.interval
        additions = self._new_anchors(model, scores, eligible, xyz)
        mature = self.observations > 0.8 * cfg.interval
        scale = torch.maximum(model.scales.amax(-1), model.params["offset_log_scales"].exp().amax(-1))
        prune = mature & (opacity < cfg.prune_opacity * self.observations) & (scale > 0.1 * self.extent)
        retained = (~prune).nonzero().flatten()
        if not len(retained) and additions is None:
            retained = self.positive_opacity.argmax().reshape(1)
        self.offset_visits[eligible] = 0
        self.offset_gradient[eligible] = 0
        self.positive_opacity[mature] = 0
        self.observations[mature] = 0
        visits = self.observations[retained]
        if additions is None:
            children = retained.new_empty(0)
            self._replace(model, optimizer, retained, children)
        else:
            children, positions, features, log_widths = additions
            self._replace(model, optimizer, retained, children, child_means=positions, child_log_scales=log_widths)
            new = slice(len(retained), None)
            model.params["latent"][new] = features
            model.params["offsets"][new] = 0
            model.params["offset_log_scales"][new] = log_widths
            model.params["quats"][new] = 0
            model.params["quats"][new, 0] = 1
            model.params["opacity_logits"][new] = math.log(0.1 / 0.9)
        model.params["log_scales"].clamp_max_(0.05)
        self.observations = torch.cat((visits, visits.new_zeros(len(children))))
        for name in ("offset_visits", "offset_gradient", "positive_opacity"):
            value = getattr(self, name)
            fresh = value.new_zeros((len(children), *value.shape[1:]))
            setattr(self, name, torch.cat((value[retained], fresh)))
