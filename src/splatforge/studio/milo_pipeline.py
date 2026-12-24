"""MILo representation callbacks consumed by the existing normal Trainer."""

from itertools import chain
from dataclasses import replace

import torch

from .losses import paper_photometric_loss, photometric_loss, surface_depth_geometry
from .milo_mesh import gaussian_pivots, gaussian_pivot_mesh, triangulate_pivots_scipy_cpu_reference
from .milo_population import (
    clone_critical_gaussians, critical_gaussians, gaussian_contributions,
    reinitialize_gaussians, sample_depth_points, sample_important_gaussians, ProgressiveDensifier,
)
from .milo_raster_reference import IndependentMeshRenderer
from .milo_state import MiloMeshState
from .milo_supervision import (
    DepthObservation, fuse_signed_distances, fuse_pivot_tsdf, mesh_consistency_losses, mesh_image_means, occupancy_means,
    mesh_interior_labels, raw_sdf_initialization, volumetric_normal_loss,
)
from .pipeline import GaussianPipeline
from .renderers import GaussianView


class MiloPipeline(GaussianPipeline):
    def __init__(self, config, method):
        self.dtu = config.author_recipe
        if self.dtu:
            self.densifier_type = ProgressiveDensifier
            method.training_step = dtu_training_step
        self.mesh_start = 20000 if self.dtu else 8000
        super().__init__(config, method)
        self.native = config.render.backend == 'cuda-milo'
        self.mesh_state = MiloMeshState(device=self.model.device, dtype=self.model.means.dtype,
                                        paper_geometry=config.milo.photometric_reduction == 'pixel-mean',
                                        native=self.native, local_support=config.milo.mesh_backend == 'cuda-edge-aa-supported')
        if self.native:
            from .milo_surface import EdgeMeshRenderer
            self.mesh_renderer = EdgeMeshRenderer(config.render.near, config.render.far)
        else:
            self.mesh_renderer = IndependentMeshRenderer(config.render.near, config.render.far, config.render.tile_size)
        self.completed_step = 0
        self._loss_step = 0
        self.mesh_initialization = None
        self.population_events = {'aggressive_clone': 0, 'depth_reinitialization': 0, 'base_prune': 0}
        if self.dtu:
            self.population_events.update(growth=0, opacity_reset=0, sdf_fusion=0)
            self.cameras = [s['camera'] for s in self._training_samples()]
            self.refresh_filter()
            if self.config.loss.multiview:
                self._setup_pairs()

    def _setup_pairs(self):
        from ..providers.torch.gaussian.milo_match import camera_pairs
        self.pairs = camera_pairs(self.cameras, self.data.train_indices)

    def enable_radegs_pairs(self):
        """Explicit fork from a saved DTU prefix before any geometry losses."""
        if (not self.dtu or self.config.loss.multiview != 0.
                or not 0 < self.completed_step < self.config.loss.geometric_start
                or self.mesh_state.active):
            raise ValueError('RaDe-GS pairs require a DTU prefix before geometric regularization')
        self._setup_pairs()
        self.config.loss.multiview = 1.
        self.config.validate()

    @torch.no_grad()
    def refresh_filter(self):
        from ..integrations.radegs_filter3d import sampling_interval
        render = self.config.render
        interval, seen = sampling_interval(self.model.means, self.cameras, near=render.near, far=render.far)
        if not bool(seen.any()):
            raise ValueError('No visible training points for MILo DTU sampling')
        self.sigma = torch.where(seen, interval, interval.max()) * (.2 ** .5)

    def _filtered_scene(self):
        from ..integrations.radegs_filter3d import convolve_fields
        scene = GaussianView.from_model(self.model)
        scale, opacity = convolve_fields(scene.scales, scene.opacities, self.sigma)
        return replace(scene, scales=scale, opacities=opacity)

    def render(self, camera, *, selected=None):
        if self.dtu:
            return self.renderer.render(self._filtered_scene(), camera, selected=selected)
        return super().render(camera, selected=selected)

    def parameters(self):
        return chain(self.model.parameters(), self.mesh_state.parameters())

    def parameter_groups(self):
        return [*super().parameter_groups(), self.mesh_state.parameter_group()]

    def training_loss(self, sample, step):
        if (step >= self.mesh_start) != self.mesh_state.active:
            raise ValueError(f'MILo mesh activation must match the actual {self.mesh_start}-step state boundary')
        self._loss_step = step
        # MILo Eq. (3) has no depth-distortion objective. The original batched
        # API still computes depth/normals when geometric=False; it disables
        # only the unused L1/L2 distortion outputs.
        render_training = getattr(self.renderer, 'render_training', None)
        output = (render_training(GaussianView.from_model(self.model), sample['camera'], geometric=False)
            if render_training is not None else self.render(sample['camera']))
        prediction = self.model.compensate(output.rgb, sample['index'])
        if self.config.milo.photometric_reduction == 'pixel-mean':
            terms = self._image_mean_losses(sample, output, prediction, step)
            return sum(terms.values()), terms, output
        # All image terms use the same sum over pixels. Color/SSIM channels are
        # averaged by the owned photometric primitive; this reduction is saved
        # in config rather than silently rescaling only the mesh terms.
        photo = (self.model.decoupled_appearance.photometric_loss(prediction, sample['image'], sample['index'], .2)
                 if self.dtu else photometric_loss(prediction, sample['image'], .2))
        terms = {'photometric': photo * sample['camera'].width * sample['camera'].height}
        if step + int(self.dtu) >= self.config.loss.geometric_start:
            normal, valid = self.ops('geometry.depth_normals@1', output.depth.squeeze(-1), sample['camera'].K)
            valid = valid & (sample['mask'].squeeze(-1) > 0)
            terms['volumetric_normal'] = .05 * volumetric_normal_loss(output.normals, normal, valid)
            if self.dtu and self.config.loss.multiview:
                from ..providers.torch.gaussian.milo_match import paired_losses
                terms.update(paired_losses(self, sample, output))
            if step >= self.mesh_start:
                mesh = self.mesh_state(self.model.means, self.model.quats, self.model.params['log_scales'])
                mesh_render = self.mesh_renderer.render(mesh, sample['camera'])
                depth = output.median_depth if self.dtu else output.depth
                if self.dtu:
                    normal, valid = self.ops('geometry.depth_normals@1', depth.squeeze(-1), sample['camera'].K)
                    valid = valid & (sample['mask'].squeeze(-1) > 0)
                surface = mesh_consistency_losses(depth, normal, mesh_render, valid)
                surface.update(self.mesh_state.regularization())
                # DTU uses .01 for depth/normal and .001 for both signed-field terms.
                terms.update({k: v * .2 for k, v in surface.items()} if self.dtu else surface)
        return sum(terms.values()), terms, output

    def _image_mean_losses(self, sample, output, prediction, step):
        terms = {'photometric': paper_photometric_loss(prediction, sample['image'], .2)}
        if step + 1 < self.config.loss.geometric_start:
            return terms
        camera = sample['camera']
        intrinsics = camera.K.clone()
        intrinsics[0, 2], intrinsics[1, 2] = camera.width / 2, camera.height / 2
        median_normal, _ = surface_depth_geometry(output.median_depth[..., 0], intrinsics)
        expected_normal, _ = surface_depth_geometry(output.depth[..., 0], intrinsics)
        depth_normal = .4 * median_normal + .6 * expected_normal
        terms['volumetric_normal'] = self.config.loss.normal * (1 - (output.normals * depth_normal).sum(-1)).mean()
        if self.mesh_state.active:
            mesh = self.mesh_state(self.model.means, self.model.quats, self.model.params['log_scales'])
            rendered_mesh = self.mesh_renderer.render(mesh, camera)
            terms.update(mesh_image_means(output.median_depth, median_normal, rendered_mesh, self.camera_extent))
            terms.update(occupancy_means(self.mesh_state.raw_sdf, self.mesh_state.interior))
        return terms

    def after_backward(self, output):
        if self._loss_step < self.config.densify.stop:
            if self.native:
                # The loss is a pixel sum. The standard densification threshold
                # is calibrated on a mean. Convert only the statistic, never
                # the gradients used by Adam.
                pixels = output.rgb.shape[0] * output.rgb.shape[1]
                xy = output.projected_means
                projected = xy.detach()
                projected.grad = xy.grad / pixels
                projected.absgrad = xy.absgrad / pixels
                output = replace(output, projected_means=projected)
            self.densifier.observe(output, self.model)

    def _training_samples(self):
        for index in self.data.train_indices:
            yield self.data.sample(index, self.model.device)

    @torch.no_grad()
    def _contributions(self, *, include_depth=False):
        scene = self._filtered_scene() if self.dtu else None
        for sample in self._training_samples():
            if self.native:
                contribution = self.renderer.contributions(
                    self.model, sample['camera'], include_depth=include_depth, scene=scene)
            else:
                contribution = gaussian_contributions(self.model, sample['camera'], self.config.render,
                    self.ops, include_depth=include_depth)
            yield sample, contribution

    @torch.no_grad()
    def _aggressive_clone(self, optimizer):
        strength = self.model.means.new_zeros(self.model.count)
        for _, contribution in self._contributions():
            strength = torch.maximum(strength, contribution.critical_strength)
        ids = critical_gaussians(strength)
        added = clone_critical_gaussians(self.model, self.densifier, optimizer, ids)
        self.population_events['aggressive_clone'] += 1
        return added

    @torch.no_grad()
    def _depth_reinitialize(self, optimizer):
        samples = ((sample['camera'], sample['image'], contribution)
            for sample, contribution in self._contributions(include_depth=True))
        points, colors = sample_depth_points(samples, self.model.count, seed=self.config.train.seed)
        reinitialize_gaussians(self.model, self.densifier, optimizer, points, colors)
        self.population_events['depth_reinitialization'] += 1

    @torch.no_grad()
    def _gaussian_depth_observations(self, scene=None):
        for sample in self._training_samples():
            output = (self.render(sample['camera']) if scene is None
                else self.renderer.render(scene, sample['camera']))
            depth = (output.median_depth if self.dtu or self.mesh_state.paper_geometry else output.depth).detach()
            valid = torch.isfinite(depth[..., 0]) & (depth[..., 0] > 0) & (output.alpha[..., 0] > 0)
            yield DepthObservation(sample['camera'], depth, valid)

    @torch.no_grad()
    def _mesh_depth_observations(self, mesh=None, *, sites=None, log_scales=None):
        if mesh is None:
            mesh = self.mesh_state(self.model.means, self.model.quats, self.model.params['log_scales'])
        trusted = None
        if self.config.milo.mesh_backend == 'cuda-edge-aa-trusted-interior':
            from .milo_surface import supported_faces
            if sites is None:
                ids = self.mesh_state.pivot_ids
                log_scales = self.model.params['log_scales'][ids]
                sites = gaussian_pivots(self.model.means[ids], self.model.quats[ids], log_scales).reshape(-1, 3)
            trusted = supported_faces(mesh, sites, log_scales)
        for sample in self._training_samples():
            rendered = self.mesh_renderer.render(mesh, sample['camera'])
            valid = rendered.valid
            if trusted is not None:
                # An unsupported foreground hit cannot certify that a site
                # lies inside. The full mesh still drives both image losses.
                valid = valid & trusted[rendered.face_ids.clamp_min(0)]
            yield DepthObservation(sample['camera'], rendered.depth, valid)

    @torch.no_grad()
    def _initial_field(self, sites, scene=None):
        band = self.config.milo.sdf_initialization_scale
        if band == 'observed-global-absmax':
            band = None
        distances, observations = fuse_signed_distances(
            sites, self._gaussian_depth_observations(scene), truncation=band)
        seen = observations > 0
        if not bool(seen.any()):
            raise ValueError('no selected MILo site has an input-rendered depth observation')
        scale = distances[seen].abs().max() if band is None else distances.new_tensor(band)
        if not bool(torch.isfinite(scale) & (scale > 0)):
            raise ValueError('MILo observed signed-distance initialization has zero/nonfinite scale')
        initialized = torch.where(seen, distances, scale)
        return raw_sdf_initialization(initialized, scale).reshape(-1, 9), seen, scale

    @torch.no_grad()
    def _initialize_mesh(self, optimizer, step):
        paper = self.mesh_state.paper_geometry
        if paper and self.model.count <= self.config.milo.pivot_gaussians:
            selected = torch.arange(self.model.count, device=self.model.device)
        else:
            importance = self.model.means.new_zeros(self.model.count)
            pixels = 0
            for sample, contribution in self._contributions():
                importance += contribution.importance
                pixels += sample['camera'].width * sample['camera'].height
            selected = sample_important_gaussians(importance/pixels,
                self.config.milo.pivot_gaussians, seed=self.config.train.seed)
        old_count = self.model.count
        means, quats = self.model.means[selected], self.model.quats[selected]
        log_scales = self.model.params['log_scales'][selected]
        scene = GaussianView(means, quats, log_scales.exp(), self.model.opacities[selected],
            self.model.sh[selected], int(self.model.active_sh_degree))
        if self.dtu:
            filtered = self._filtered_scene()
            scene = replace(scene, scales=filtered.scales[selected], opacities=filtered.opacities[selected])
        radius = self.mesh_state.radius_factor(old_count, len(selected))
        sites = gaussian_pivots(means, quats, log_scales, radius_factor=radius).reshape(-1, 3)
        if paper:
            scale = .002 * self.camera_extent
            field, observations = fuse_pivot_tsdf(sites, self._gaussian_depth_observations(), scale)
            raw_sdf = torch.atanh(.99 * field).reshape(-1, 9)
            seen = observations > 0
        else:
            raw_sdf, seen, scale = self._initial_field(sites, scene)
        if self.native:
            from .milo_surface import triangulate, EdgeTable, supported_mesh
            cells = triangulate(sites)
            table = EdgeTable(cells, len(sites))
            prepared_mesh = table.extract(sites, raw_sdf.tanh().reshape(-1))
            if self.mesh_state.local_support:
                prepared_mesh = supported_mesh(prepared_mesh, sites, log_scales)
        else:
            cells = triangulate_pivots_scipy_cpu_reference(sites)
            prepared_mesh = gaussian_pivot_mesh(means, quats, log_scales, raw_sdf, cells,
                                               radius_factor=radius, filter_large_edges=paper)
        if not len(prepared_mesh.faces):
            raise ValueError('MILo input-rendered SDF initialization has no surface')
        # Raster/dependency/topology failures occur before population or Adam
        # mutation, preserving the last volume state for a diagnosed repair.
        observations = self._mesh_depth_observations(prepared_mesh, sites=sites, log_scales=log_scales)
        interior = (fuse_pivot_tsdf(sites, observations, 1., binary=True)[0]
                    if paper else mesh_interior_labels(sites, observations)).reshape(-1, 9)
        group = [g for g in optimizer.param_groups if g.get('name') == 'milo_raw_sdf']
        if len(group) != 1 or len(group[0]['params']) != 1 or group[0]['params'][0] is not self.mesh_state.raw_sdf:
            raise ValueError('MILo initialization requires its bound empty SDF optimizer group')
        ids = selected
        if not paper:
            self.densifier._replace(self.model, optimizer, selected, selected.new_empty(0))
            if self.dtu:
                self.sigma = self.sigma[selected]
            ids = torch.arange(self.model.count, device=self.model.device)
            self.population_events['base_prune'] += 1
        self.mesh_state.initialize(ids, raw_sdf, cells, step=step, optimizer=optimizer)
        if self.native:
            self.mesh_state.edge_table = table
        self.mesh_state.interior.copy_(interior)
        self.mesh_state.interior_step.fill_(step)
        self.mesh_initialization = {'step': step, 'gaussians_before': old_count,
            'pivot_gaussians': len(ids), 'observed_sites': int(seen.sum()),
            'unobserved_sites': int((~seen).sum()), 'distance_scale': float(scale),
            'scale_policy': self.config.milo.sdf_initialization_scale,
            'topology_backend': self.config.milo.topology_backend}

    @torch.no_grad()
    def _fuse_moving_sites(self):
        # Keep the same Parameter and moments. Interpolate in bounded signed
        # distance so saturated endpoints don't dominate a moving average.
        sites = gaussian_pivots(self.model.means, self.model.quats,
                                self.model.params['log_scales']).reshape(-1, 3)
        observed, seen, _ = self._initial_field(sites)
        raw = self.mesh_state.raw_sdf
        fused = torch.lerp(raw.tanh(), observed.tanh(), .4)
        raw.copy_(torch.where(seen.view_as(raw), raw_sdf_initialization(fused, 1.), raw))
        self.population_events['sdf_fusion'] += 1

    @torch.no_grad()
    def after_step(self, step, optimizer):
        if step <= self.completed_step:
            raise ValueError('MILo population callbacks require a new completed optimizer step')
        if not self.dtu and step < 3000:
            self.densifier.after_step(step, self.model, optimizer)
            if step >= 500 and step % 250 == 0:
                self._aggressive_clone(optimizer)
            if step == 2000:
                self._depth_reinitialize(optimizer)
        if step == self.mesh_start:
            self._initialize_mesh(optimizer, step)
        if step >= self.mesh_start:
            if not self.mesh_state.active:
                raise ValueError('MILo cannot skip its mesh initialization boundary')
            refreshed = self.mesh_state.refresh_topology(self.model.means, self.model.quats,
                                                         self.model.params['log_scales'], step)
            if self.dtu and self.mesh_start < step <= 25000 and step % 500 == 0:
                self._fuse_moving_sites()
            if refreshed and self.mesh_state.paper_geometry and step + 1 < 13001:
                ids = self.mesh_state.pivot_ids
                radius = self.mesh_state.radius_factor(self.model.count, len(ids))
                sites = gaussian_pivots(self.model.means, self.model.quats, self.model.params['log_scales'],
                                        pivot_ids=ids, radius_factor=radius)
                field, _ = fuse_pivot_tsdf(sites.reshape(-1, 3), self._gaussian_depth_observations(),
                                           .002 * self.camera_extent)
                base = .99 * field.reshape_as(self.mesh_state.raw_sdf)
                previous = self.mesh_state.raw_sdf.tanh()
                mixed = torch.where(self.mesh_state.base_nonzero, torch.lerp(previous, base, .4), base)
                self.mesh_state.raw_sdf.copy_(torch.atanh(mixed))
                self.mesh_state.base_nonzero.copy_(base.ne(0))
            if self.mesh_state.refresh_due(step, int(self.mesh_state.interior_step), 200):
                self.mesh_state.refresh_interior(self.model.means, self.model.quats,
                    self.model.params['log_scales'], self._mesh_depth_observations(), step)
        self.completed_step = step

    def statistics(self):
        return {**super().statistics(), 'mesh_active': self.mesh_state.active,
            'mesh_pivots': len(self.mesh_state.pivot_ids), 'tetrahedra': len(self.mesh_state.cells),
            'phase': 'photometric' if self.completed_step < self.config.loss.geometric_start else (
                'volumetric' if self.completed_step < self.mesh_start else 'mesh')}

    def state_dict(self):
        return {**super().state_dict(), 'milo': {'mesh': self.mesh_state.state_dict(),
            **({'sampling_sigma': self.sigma} if self.dtu else {}),
            'completed_step': self.completed_step, 'initialization': self.mesh_initialization,
            'population_events': dict(self.population_events)}}

    def load_state_dict(self, state):
        if 'milo' not in state:
            raise ValueError('a Gaussian-only checkpoint is not a MILo mesh/training state')
        super().load_state_dict(state)
        own = state['milo']
        self.mesh_state.load_state_dict(own['mesh'])
        self.completed_step = own['completed_step']
        self.mesh_initialization = own['initialization']
        self.population_events = dict(own['population_events'])
        if self.dtu:
            self.sigma = own['sampling_sigma'].to(self.model.means)
            if self.sigma.shape != (self.model.count,):
                raise ValueError('Restored MILo DTU 3D filter has stale population')
        if (self.completed_step >= self.mesh_start) != self.mesh_state.active:
            raise ValueError('restored MILo stage and mesh activation disagree')
        if self.mesh_state.active and int(self.mesh_state.pivot_ids.max()) >= self.model.count:
            raise ValueError('restored MILo pivots address a different Gaussian population')


def dtu_training_step(context):
    """Update progressive DTU density before Adam, then update the live mesh."""
    from .step import StepResult

    p, opt = context.pipeline, context.optimizer
    step = context.iteration + 1
    p.model.train()
    opt.zero_grad(set_to_none=True)
    p.update_learning_rates(step, opt)
    loss, terms, rendered = p.training_loss(context.sample(), context.iteration)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite MILo DTU loss')
    loss.backward()
    grads = [torch.isfinite(v.grad).all() for v in p.parameters() if v.grad is not None]
    if not grads or not torch.stack(grads).all():
        raise FloatingPointError('Non-finite MILo DTU gradient')
    context.begin_update()
    cfg = p.config.densify
    if step < cfg.stop:
        p.after_backward(rendered)
        if step > cfg.start and step % cfg.interval == 0:
            p.densifier.grow(p.model, opt)
            p.refresh_filter()
            p.population_events['growth'] += 1
        if step % cfg.reset_opacity_every == 0:
            p.densifier.reset_opacity(p.model, opt, p.sigma)
            p.population_events['opacity_reset'] += 1
    elif cfg.stop < step < 29900 and step % 100 == 0:
        p.refresh_filter()
    opt.step()
    p.after_step(step, opt)
    return StepResult(loss.detach(), {k: v.detach() for k, v in terms.items()})
