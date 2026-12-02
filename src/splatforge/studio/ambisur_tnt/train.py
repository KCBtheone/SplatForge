"""Optimize a single prepared COLMAP scene."""

from dataclasses import asdict
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from torch import nn

from ..artifacts import atomic_json, save_checkpoint
from .data import FrameCache, load_initial_points, load_views, prior_paths
from .model import add_observation, densify, initialize_model, make_optimizer, reset_opacity, trim, write_ply
from .objectives import multi_view_loss, normal_weights, photo_loss
from .render import Geometry, depth_normals, render, sh_colors


@torch.no_grad()
def sh_labels(rest, recipe):
    magnitude = rest.square().sum((1, 2)).clamp_min(1e-8).sqrt()
    fractions = magnitude.new_tensor([recipe.sh_low_quantile, recipe.sh_high_quantile])
    low, high = torch.quantile(magnitude, fractions)
    return (magnitude > high) | (magnitude < low.clamp_max(recipe.sh_low_cap))


def checkpoint_state(params, optimizer, exposure, exposure_optimizer, stats,
                     step, recipe, names, deck, rng, patch_rng, device):
    return {
        "params": dict(params.items()),
        "optimizer": optimizer.state_dict(),
        "exposure": exposure.detach(),
        "exposure_optimizer": exposure_optimizer.state_dict(),
        "stats": stats,
        "iteration": step,
        "recipe": asdict(recipe),
        "images": names,
        "deck": deck,
        "view_rng": rng.getstate(),
        "patch_rng": patch_rng.get_state(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def train(source: Path, output: Path, recipe, device, *, initial_ply=None, images="images",
          priors=None, resume=None, checkpoint_every=0, raster_backend=None):
    start = perf_counter()
    use_cuda = device.type == "cuda"
    backend = raster_backend or ("cuda" if use_cuda else "torch")
    rng = Random(recipe.seed)
    torch.manual_seed(recipe.seed)
    if use_cuda:
        if device.index is not None:
            torch.cuda.set_device(device)
        torch.backends.cudnn.deterministic = True
    patch_rng = torch.Generator(device=device).manual_seed(recipe.seed)
    views, extent = load_views(source, recipe, device, images)
    if extent <= 0:
        raise ValueError("Training requires cameras at more than one position.")
    prior_root = source if priors is None else priors
    if recipe.depth_weight or recipe.sh_weight:
        missing = [path for view in views for path in prior_paths(prior_root, view) if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} metric prior files missing, first is {missing[0]}")
    names = [view.image.name for view in views]
    shuffled = list(range(len(views)))
    rng.shuffle(shuffled)
    deck = []
    saved = torch.load(resume, map_location="cpu", weights_only=True) if resume is not None else None
    if saved is None:
        if initial_ply is None and priors is not None and (priors / "seed.ply").is_file():
            initial_ply = priors / "seed.ply"
        points, colors = load_initial_points(source, initial_ply)
        params = initialize_model(points, colors, device)
        exposure = nn.Parameter(params["means"].new_zeros((len(views), 2)))
        stats = params["means"].new_zeros((len(params["means"]), 4))
        first = 1
    else:
        if saved["recipe"] != asdict(recipe) or saved["images"] != names:
            raise ValueError("The checkpoint requires the original recipe and camera list.")
        params = nn.ParameterDict({name: tensor.to(device) for name, tensor in saved["params"].items()})
        exposure = nn.Parameter(saved["exposure"].to(device))
        stats = saved["stats"].to(device)
        first = saved["iteration"] + 1
        if not 1 < first <= recipe.iterations + 1:
            raise ValueError("The checkpoint iteration is outside the configured schedule.")
        deck = list(saved["deck"])
        rng.setstate(saved["view_rng"])
        torch.set_rng_state(saved["cpu_rng"])
        patch_rng.set_state(saved["patch_rng"])
        if use_cuda:
            if saved["cuda_rng"] is None:
                raise ValueError("Resume with the same device type that created the checkpoint.")
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        elif saved["cuda_rng"] is not None:
            raise ValueError("Resume with the same device type that created the checkpoint.")
    optimizer = make_optimizer(params, recipe, extent, fused=use_cuda)
    exposure_opt = torch.optim.Adam([exposure], lr=0.001, betas=(0.9, 0.99))
    if saved is not None:
        optimizer.load_state_dict(saved["optimizer"])
        exposure_opt.load_state_dict(saved["exposure_optimizer"])
        del saved
    cache = FrameCache(prior_root, recipe, device)
    output.mkdir(parents=True, exist_ok=resume is not None)
    print(f"Training with {backend}, {len(views)} cameras, {len(params['means'])} Gaussians", flush=True)
    if recipe.depth_weight or recipe.sh_weight:
        print(f"Prior depth scale {cache.depth_scale:.9g}", flush=True)
    for step in range(first, recipe.iterations + 1):
        progress = min(step / recipe.position_lr_steps, 1)
        optimizer.param_groups[0]["lr"] = extent * recipe.position_lr_start * (
            recipe.position_lr_end / recipe.position_lr_start
        ) ** progress
        if not deck:
            deck = list(shuffled)
        view = views[deck.pop(rng.randrange(len(deck)))]
        reference = cache.get(view, "rgb").float() / 255.0
        geometry = Geometry.from_parameters(params)
        rgb = sh_colors(geometry.means, params["dc"], params["rest"], view.center, min(step // 1000, 3))
        density_stats = step < recipe.densify_until
        use_sh = recipe.sh_weight > 0 and step > recipe.sh_from and step > recipe.depth_from
        labels = sh_labels(params["rest"], recipe) if use_sh else None
        ray_weight = recipe.ray_weight if recipe.ray_from < step <= recipe.densify_until else 0.0
        if recipe.sh_weight == 0 and step > max(recipe.sh_from, recipe.depth_from):
            ray_weight *= 2
        rendered = render(geometry, view, recipe, colors=rgb, labels=labels, ray_weight=ray_weight,
                          observe=density_stats, absolute_stats=density_stats, backend=backend)
        loss = photo_loss(rendered.rgb, reference, exposure[view.uid], recipe.exposure and step > 1000,
                          recipe.ssim_weight)
        visible = rendered.radii > 0
        smallest = geometry.scale.min(1).values
        loss = loss + recipe.scale_weight * (smallest * visible).sum() / visible.sum().clamp_min(1)

        if step > recipe.geometry_from or use_sh:
            _, rays = view.pixels()
            normals = depth_normals(rendered.depth, rays) * rendered.alpha[None]
        if step > recipe.geometry_from:
            normal_error = (normals - rendered.normals).abs().sum(0)
            loss = loss + recipe.normal_weight * (normal_error * normal_weights(reference)).mean()
            if view.neighbors:
                target = views[rng.choice(view.neighbors)]
                neighbor = render(geometry, target, recipe, backend=backend)
                loss = loss + multi_view_loss(rendered, neighbor, view, target, cache, recipe, step,
                                              patch_rng, accelerated=backend == "cuda")

        if step > recipe.depth_from and (recipe.depth_weight or use_sh):
            prior, mask = cache.get(view, "prior")
            loss = loss + recipe.depth_weight * ((prior - rendered.depth).abs() * mask).mean() / extent
            if use_sh:
                prior_normal = depth_normals(prior, rays)
                angular_error = 1 - (prior_normal * normals).sum(0)
                fraction = (step - recipe.geometry_from) / max(1, recipe.iterations - recipe.geometry_from)
                weight = recipe.sh_weight * recipe.sh_decay ** fraction
                selection = rendered.uncertainty[0].detach() * mask
                (weight * (angular_error * selection).mean()).backward(retain_graph=True)
                if density_stats:
                    rendered.centers.grad = None
                    rendered.absolute.grad = None
        loss.backward()

        if density_stats:
            add_observation(stats, rendered, view)
            if step > recipe.densify_from and step % recipe.densify_interval == 0:
                stats = densify(params, optimizer, stats, recipe, extent, step)
            if recipe.trim_interval and step % recipe.trim_interval == 0:
                with torch.no_grad():
                    current = Geometry.from_parameters(params)
                    count = torch.zeros_like(current.opacity[:, 0], dtype=torch.int32)
                    for viewpoint in views:
                        observed = render(current, viewpoint, recipe, observe=True, observation_only=True,
                                          backend=backend)
                        count += observed > 0
                    if (count < 2).any():
                        stats = trim(params, optimizer, stats, count >= 2)
            if step % recipe.opacity_reset == 0 or (recipe.white_background and step == recipe.densify_from):
                reset_opacity(params, optimizer)
        if step < recipe.iterations:
            optimizer.step()
            exposure_opt.step()
        optimizer.zero_grad(set_to_none=True)
        exposure_opt.zero_grad(set_to_none=True)
        if step == first or step % 100 == 0 or step == recipe.iterations:
            value = float(loss.detach())
            if not torch.isfinite(loss.detach()):
                raise RuntimeError(f"Training loss became non-finite at step {step}.")
            print(f"step {step}/{recipe.iterations} loss={value:.6f} points={len(params['means'])}", flush=True)
        if checkpoint_every and (step % checkpoint_every == 0 or step == recipe.iterations):
            state = checkpoint_state(params, optimizer, exposure, exposure_opt, stats, step, recipe,
                                     names, deck, rng, patch_rng, device)
            save_checkpoint(output / f"checkpoint_{step}.pt", state)

    if not all(bool(torch.isfinite(param).all()) for param in params.values()):
        raise RuntimeError("Training produced non-finite Gaussian parameters.")
    path = output / "point_cloud.ply"
    temporary = output / "point_cloud.tmp.ply"
    write_ply(temporary, params)
    temporary.replace(path)
    save_checkpoint(output / "exposure.pt", exposure.detach().cpu())
    elapsed = perf_counter() - start
    atomic_json(output / "run.json", {
        "recipe": asdict(recipe), "cameras": len(views), "gaussians": len(params["means"]),
        "raster": backend, "training_seconds": elapsed,
    })
    print(f"Saved {path} in {elapsed:.2f}s", flush=True)
    return path
