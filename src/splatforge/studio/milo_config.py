"""Explicit base MILo recipe; paper schedules are not shortened for tests."""

from dataclasses import dataclass, field

from .config import StudioConfig


@dataclass
class MiloConfig:
    # The default extraction budget is 5.4M sites, nine per selected Gaussian.
    pivot_gaussians: int = 600_000
    variant: str = 'base'
    topology_backend: str = 'scipy-cpu-reference'
    mesh_backend: str = 'torch-polygon-reference'
    photometric_reduction: str = 'pixel-mean'
    sdf_initialization_scale: str | float = 'camera-extent-tsdf'


@dataclass
class MiloStudioConfig(StudioConfig):
    method: str = 'milo'
    milo: MiloConfig = field(default_factory=MiloConfig)
    author_recipe: bool = False

    def validate(self):
        if type(self.author_recipe) is not bool:
            raise ValueError('MILo author_recipe must be boolean')
        if self.author_recipe:
            if (self.render.backend != 'cuda-milo' or self.data.init_from_priors
                    or self.data.init_mask_filter != 'none' or self.model.appearance):
                raise ValueError('MILo DTU requires cuda-milo, COLMAP and decoupled appearance')
            self.model.paper_decoupled_appearance = self.model.paper_sh_lr_split = True
            self.render.tile_size, self.render.eps2d = 8, 0.
            self.render.near, self.render.far = .2, 100.
            self.render.background = (0., 0., 0.)
            self.densify.stop, self.densify.prune_opacity = 15000, .05
            # Preserve the original Studio DTU schedule on old checkpoints.
            # The recorded R2 benchmark has a later start and a lower opacity LR.
            if self.loss.geometric_start == 3000:
                self.loss.geometric_start = 7000
            if self.loss.geometric_start == 15000 and self.train.opacity_lr != .025:
                raise ValueError('MILo DTU at 15000 requires train.opacity_lr=0.025')
            self.milo.photometric_reduction = 'pixel-sum-channel-mean'
            self.milo.topology_backend = 'cgal'
            self.milo.mesh_backend = 'cuda-edge-aa-supported'
            self.milo.pivot_gaussians = 600000
            self.milo.sdf_initialization_scale = .002
            if self.loss.multiview == 1.:
                self.loss.multiview_geometry = .02
                self.loss.multiview_photometric = .3
                self.loss.multiview_pixel_threshold = 1.
                self.loss.patch_radius, self.loss.patch_stride = 3, 1
            elif self.loss.multiview != 0.:
                raise ValueError('MILo DTU loss.multiview must be 0 or 1')
        super().validate()
        if self.method != 'milo' or self.milo.variant != 'base':
            raise ValueError('this recipe implements the MILo base/RaDe-GS variant')
        if type(self.milo.pivot_gaussians) is not int or self.milo.pivot_gaussians < 1:
            raise ValueError('milo.pivot_gaussians must be a positive integer')
        if self.author_recipe:
            if self.loss.geometric_start not in (7000, 15000) or (self.loss.ssim, self.loss.normal, self.loss.depth_distortion) != (.2, .05, 0.):
                raise ValueError('MILo DTU requires a 7000 or 15000-step normal start and fixed loss weights')
            if self.densify.start != 500 or self.train.steps > 30000:
                raise ValueError('MILo DTU densifies at 500..15000 and trains for at most 30000 steps')
            return self
        if self.render.backend == 'cuda-milo':
            raise ValueError('cuda-milo requires the explicit DTU option author_recipe=true')
        if self.milo.topology_backend != 'scipy-cpu-reference' or self.milo.mesh_backend != 'torch-polygon-reference':
            raise ValueError('MILo topology/mesh backends must be explicitly implemented')
        profiles = {('pixel-mean', 'camera-extent-tsdf'), ('pixel-sum-channel-mean', 'observed-global-absmax')}
        if (self.milo.photometric_reduction, self.milo.sdf_initialization_scale) not in profiles:
            raise ValueError('MILo reduction and SDF initialization cannot change silently')
        if (self.loss.ssim, self.loss.normal, self.loss.geometric_start, self.loss.depth_distortion, self.loss.multiview) != (.2, .05, 3000, 0., 0.):
            raise ValueError('MILo paper losses and the 3000-step normal start are fixed')
        if self.densify.start != 500 or self.densify.stop != 3000 or self.train.steps > 18000:
            raise ValueError('MILo uses 500..3000 densification and at most 18000 training steps')
        if self.model.appearance:
            raise ValueError('the base MILo recipe has no appearance embedding')
        return self
