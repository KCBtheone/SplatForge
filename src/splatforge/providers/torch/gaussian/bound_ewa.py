"""Perspective EWA with a fixed set of Gaussians on a moving surface."""

import numpy as np
import torch
from torch.nn import functional as F

from ....studio.native_kernels import _launch
from ....studio.renderers import RenderOutput
from .reference import rotation_matrix, sh_color
from .stochastic_raster import _bins


class _Composite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, offsets, ids, k, w, h, sparse=False):
        ctx.sparse = sparse
        ctx.dims = np.int32(w), np.int32(h)
        ctx.threads = (len(offsets)-1)*256
        image = rows.new_empty((h, w, 10))
        chosen = offsets.new_empty((h, w))
        _launch("bound_ewa_pixels<false>", ctx.threads, rows, rows, offsets, ids, k,
                *ctx.dims, image, chosen, np.uint64(0), np.uint64(0), templated=False)
        ctx.save_for_backward(rows, offsets, ids, k, image, chosen)
        return image

    @staticmethod
    def backward(ctx, upstream):
        rows, offsets, ids, k, image, chosen = ctx.saved_tensors
        grad = torch.zeros_like(rows)
        kernel = "bound_ewa_pixels<true, true>" if ctx.sparse else "bound_ewa_pixels<true>"
        _launch(kernel, ctx.threads, rows, rows, offsets, ids, k,
                *ctx.dims, image, chosen, upstream.contiguous(), grad, templated=False)
        return (grad,) + (None,)*(len(ctx.needs_input_grad)-1)


def _footprint(xyz, axes, k, width, height, variance, near, *, scaffold=False):
    focal = k.diag()[:2]
    z = xyz[:, 2:].clamp_min(near)
    uv = xyz[:, :2] / z
    screen = uv*focal + k[:2, 2]
    limit = .65*focal.new_tensor([width, height])/focal
    slope = uv.clamp(-limit, limit)
    rows = (axes[:, :2]-slope[:, :, None]*axes[:, 2:]) * (focal/z)[:, :, None]
    a, b = rows.unbind(1)
    xx = a.square().sum(-1)+variance
    xy = (a*b).sum(-1)
    yy = b.square().sum(-1)+variance
    det = xx*yy-xy.square()
    if scaffold:
        # A very long thin splat can lose the positive low-pass determinant
        # in float32. Binning an artificial 1e-12 inverse poisons Adam even
        # when its effect on the image is negligible.
        valid = det > 0
        det = torch.where(valid, det, 1.)
    else:
        det = det.clamp_min(1.e-12)
    conic = torch.stack((yy, -xy, xx), 1) / det[:, None]
    with torch.no_grad():
        mid = .5*(xx+yy)
        radius = (3*(mid + (mid.square()-det).clamp_min(.1).sqrt()).sqrt()).ceil()
        grid = xy.new_tensor([(width+15)//16, (height+15)//16])
        lower = ((screen-.5-radius[:, None])/16).floor().clamp_min(0).minimum(grid)
        upper = ((screen-.5+radius[:, None]+15)/16).floor().clamp_min(0).minimum(grid)
        active = (xyz[:, 2] > near) & (upper > lower).all(-1)
        if scaffold:
            active &= valid
    return screen, conic, radius, lower, upper, active


class BoundEWA:
    def __init__(self, config, *, mode, **kwargs):
        self.scaffold = mode == "scaffold"
        if mode not in ("ewa", "scaffold") or config.tile_size != 16 or config.antialiased:
            raise ValueError("bound-ewa requires 16-pixel EWA tiles with the standard low-pass filter")
        self.config = config

    def render(self, scene, camera, *, selected=None):
        centers = scene.means
        if (selected is not None or not centers.is_cuda or centers.dtype != torch.float32
                or camera.K.dtype != centers.dtype):
            raise ValueError("bound-ewa requires a full float32 CUDA scene and calibration")
        rot = camera.world_to_camera[:3, :3]
        xyz = centers @ rot.T + camera.world_to_camera[:3, 3]
        if self.scaffold:
            frame = rot @ rotation_matrix(scene.quats)
            axis = scene.scales.argmin(1)
            normals = frame[torch.arange(len(xyz), device=axis.device), :, axis]
        else:
            frame = rot @ scene.axes()
            normals = frame[:, :, 2]
        normals = torch.where((xyz*normals).sum(-1, keepdim=True) > 0, -normals, normals)
        w, h, k = camera.width, camera.height, camera.K.contiguous()
        screen, conic, radius, lo, hi, seen = _footprint(
            xyz, frame*scene.scales[:, None], k, w, h, self.config.eps2d, self.config.near,
            scaffold=self.scaffold,
        )
        if self.scaffold:
            if screen.requires_grad:
                screen.retain_grad()
            rgb = scene.sh[:, 0] * 0.28209479177387814 + .5
        else:
            rgb = sh_color(scene.sh, centers-camera.origin, degree=int(scene.active_sh_degree))
        # The same 16-float layout as the conditional renderer shares its
        # tile binning and stable sort. Slot seven carries the center depth.
        rows = torch.cat((screen, conic, scene.opacities[:, None], radius[:, None],
                          xyz[:, 2:], rgb, normals, torch.zeros_like(screen)), 1).contiguous()
        if rows.shape != (len(xyz), 16) or rows.dtype != torch.float32:
            raise ValueError("unexpected bound splat layout")
        offsets, ids = _bins(rows, lo, hi, seen, w, h, clip_ellipse=self.scaffold)
        if self.scaffold:
            # Sort by camera z but composite radial distances, just as a separate
            # distance-as-colour pass would. Reuse the same transmittance for all maps.
            rows = torch.cat((rows[:, :7], xyz.norm(dim=-1, keepdim=True), rows[:, 8:]), 1)
        image = _Composite.apply(rows, offsets, ids, k, w, h, self.scaffold)
        color, mass, normal, z, zz, median = image.split((3, 1, 3, 1, 1, 1), 2)
        color = color+(1-mass)*color.new_tensor(self.config.background)
        depth = z/mass.clamp_min(1.e-8)
        variance = (mass*zz-z.square()).clamp_min(0.)
        if self.scaffold:
            radial = z
            y, x = torch.meshgrid(torch.arange(h, device=k.device)+.5, torch.arange(w, device=k.device)+.5,
                                  indexing="ij")
            depth = depth * torch.rsqrt(1+((x-k[0, 2])/k[0, 0]).square()+((y-k[1, 2])/k[1, 1]).square())[..., None]
        output = RenderOutput(color, mass, depth, F.normalize(normal, dim=-1), None, variance, median,
                            color, mass*0., screen, torch.where(seen, radius, 0.), normal,
                            "l2", camera=camera, gaussian_rows=centers)
        if self.scaffold:
            output.radial_numerator = radial
        return output


class _PhotoSSIM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, valid=False):
        if (x.dtype != torch.float32 or y.dtype != x.dtype or x.ndim != 3 or
                x.shape[-1] != 3 or y.shape != x.shape or y.requires_grad):
            raise ValueError("photometric SSIM expects float32 HWC RGB and a fixed target")
        x, y = x.contiguous(), y.contiguous()
        w = torch.arange(-5, 6, dtype=x.dtype, device=x.device).square().div_(-4.5).exp_()
        w /= w.sum()
        intermediate = x.new_empty((5, x.numel()))
        adjoint = x.new_empty((3, x.numel()))
        score = torch.empty_like(x)
        base = (x.numel(), x, x, y, w, np.int32(x.size(0)), np.int32(x.size(1)))
        _launch("sf_photo<0>", *base, np.uint64(0), intermediate, np.uint64(0), templated=False)
        _launch("sf_photo<1>", *base, intermediate, score, adjoint, templated=False)
        ctx.normalization = 1.
        if valid:
            h, width, _ = x.shape
            if min(h, width) < 11:
                raise ValueError("valid SSIM needs at least an 11 × 11 image")
            # Only the window centers are cropped. All pixels can contribute
            # to the gradient of an interior window.
            centers = adjoint.view(3, h, width, 3)
            centers[:, :5].zero_()
            centers[:, -5:].zero_()
            centers[:, :, :5].zero_()
            centers[:, :, -5:].zero_()
            score = score[5:-5, 5:-5]
            ctx.normalization = x.numel() / score.numel()
        ctx.save_for_backward(x, y, w, adjoint)
        return 1 - score.mean()

    @staticmethod
    def backward(ctx, grad):
        x, y, w, adjoint = ctx.saved_tensors
        temp = torch.empty_like(adjoint)
        output = torch.empty_like(x)
        base = (x.numel(), x, x, y, w, np.int32(x.size(0)), np.int32(x.size(1)))
        _launch("sf_photo<2>", *base, adjoint, temp, np.uint64(0), templated=False)
        if ctx.normalization != 1.:
            grad = grad * ctx.normalization
        _launch("sf_photo<3>", *base, temp, output, grad.contiguous(), templated=False)
        return (output, None, None)[:len(ctx.needs_input_grad)]


def scaffold_photometric(prediction, target, weight):
    return torch.lerp((prediction - target).abs().mean(), _PhotoSSIM.apply(prediction, target), weight)
