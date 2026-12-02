"""Tile compositing and its reverse pass in Triton."""

import torch
import triton
import triton.language as tl


@triton.jit
def _multiply(left, right):
    return left * right


@triton.jit
def _fragment(centers, shapes, ids, columns, rows, present, valid, cutoff):
    x = tl.load(centers + ids * 2, present, other=0.0)
    y = tl.load(centers + ids * 2 + 1, present, other=0.0)
    a = tl.load(shapes + ids * 4, present, other=0.0)
    b = tl.load(shapes + ids * 4 + 1, present, other=0.0)
    c = tl.load(shapes + ids * 4 + 2, present, other=0.0)
    opacity = tl.load(shapes + ids * 4 + 3, present, other=0.0)
    dx = x[:, None] - columns[None, :]
    dy = y[:, None] - rows[None, :]
    distance = a[:, None] * dx * dx + 2 * b[:, None] * dx * dy + c[:, None] * dy * dy
    falloff = tl.exp(-0.5 * distance)
    alpha = tl.minimum(0.99, opacity[:, None] * falloff)
    active = present[:, None] & valid[None, :] & (distance >= 0) & (distance <= cutoff)
    alpha = tl.where(active & (alpha >= 1.0 / 255.0), alpha, 0.0)
    return alpha, falloff, opacity, dx, dy, a, b, c


@triton.jit
def _pixel_lanes(tile, width: tl.constexpr, height: tl.constexpr, stride: tl.constexpr,
                 tile_size: tl.constexpr, pixels: tl.constexpr):
    lanes = tl.program_id(1) * pixels + tl.arange(0, pixels)
    columns = (tile % stride) * tile_size + lanes % tile_size
    rows = (tile // stride) * tile_size + lanes // tile_size
    valid = (columns < width) & (rows < height)
    return columns, rows, rows * width + columns, valid


@triton.jit
def _forward(centers, shapes, features, background, offsets, sorted_ids,
             image, final_transmission, last_position, observed, cutoff,
             width: tl.constexpr, height: tl.constexpr, stride: tl.constexpr,
             tile_size: tl.constexpr, channels: tl.constexpr, channel_block: tl.constexpr,
             pixel_block: tl.constexpr, group: tl.constexpr, observe: tl.constexpr):
    tile = tl.program_id(0)
    x, y, pixels, valid = _pixel_lanes(tile, width, height, stride, tile_size, pixel_block)
    begin = tl.load(offsets + tile).to(tl.int32)
    end = tl.load(offsets + tile + 1).to(tl.int32)
    groups = tl.arange(0, group)
    ch = tl.arange(0, channel_block)
    transmission = tl.full((pixel_block,), 1.0, tl.float32)
    live = valid
    accum = tl.full((pixel_block, channel_block), 0.0, tl.float32)
    last = tl.full((pixel_block,), 0, tl.int32)
    while (begin < end) & (tl.sum(live.to(tl.int32), 0) > 0):
        positions = begin + groups
        present = positions < end
        ids = tl.load(sorted_ids + positions, present, other=0).to(tl.int32)
        alpha, _, _, _, _, _, _, _ = _fragment(centers, shapes, ids, x, y, present, live, cutoff)
        decay = 1.0 - alpha
        remaining = transmission[None, :] * tl.associative_scan(decay, 0, _multiply)
        accepted = live[None, :] & (remaining >= 1e-4)
        prior = remaining / decay
        weights = tl.where(accepted, alpha * prior, 0.0)
        if channels > 0:
            coefficients = tl.load(features + ids[:, None] * channels + ch[None, :],
                                   present[:, None] & (ch[None, :] < channels), other=0.0)
            accum += tl.sum(weights[:, :, None] * coefficients[:, None, :], axis=0)
        if observe:
            count = tl.sum(((weights > 0.0) & (prior > 0.5)).to(tl.int32), axis=1)
            tl.atomic_add(observed + ids, count, present & (count > 0), sem="relaxed")
        last = tl.maximum(last, tl.max(tl.where(weights > 0, positions[:, None] + 1, 0), axis=0))
        live &= tl.min(remaining, axis=0) >= 1e-4
        transmission = tl.min(tl.where(accepted, remaining, transmission[None, :]), axis=0)
        begin += group
    if channels > 0:
        bg = tl.load(background + ch, ch < channels, other=0.0)
        value = accum + transmission[:, None] * bg[None, :]
        tl.store(image + ch[None, :] * (width * height) + pixels[:, None],
                 value, valid[:, None] & (ch[None, :] < channels))
    tl.store(final_transmission + pixels, transmission, valid)
    tl.store(last_position + pixels, last, valid)


@triton.jit
def _backward(centers, shapes, features, background, offsets, sorted_ids,
              image, final_transmission, last_position, upstream,
              center_grad, abs_grad, shape_grad, feature_grad, cutoff, ray_weight,
              width: tl.constexpr, height: tl.constexpr, stride: tl.constexpr,
              tile_size: tl.constexpr, channels: tl.constexpr, channel_block: tl.constexpr,
              pixel_block: tl.constexpr, group: tl.constexpr, use_absolute: tl.constexpr,
              ray_regularization: tl.constexpr):
    tile = tl.program_id(0)
    x, y, pixels, valid = _pixel_lanes(tile, width, height, stride, tile_size, pixel_block)
    start = tl.load(offsets + tile).to(tl.int32)
    ch = tl.arange(0, channel_block)
    groups = tl.arange(0, group)
    last = tl.load(last_position + pixels, valid, other=0)
    stop = tl.max(last, axis=0)
    transmission = tl.load(final_transmission + pixels, valid, other=1.0)
    image_offsets = ch[None, :] * (width * height) + pixels[:, None]
    valid_channels = valid[:, None] & (ch[None, :] < channels)
    gradient = tl.load(upstream + image_offsets, valid_channels, other=0.0)
    bg = tl.load(background + ch, ch < channels, other=0.0)
    future = transmission * tl.sum(gradient * bg[None, :], axis=1)
    if ray_regularization:
        final_color = tl.load(image + image_offsets,
                              valid_channels & (ch[None, :] >= 4) & (ch[None, :] < 7), other=0.0)
    while stop > start:
        begin = tl.maximum(start, stop - group)
        positions = stop - 1 - groups
        present = positions >= start
        ids = tl.load(sorted_ids + positions, present, other=0).to(tl.int32)
        alpha, falloff, opacity, dx, dy, a, b, c = _fragment(
            centers, shapes, ids, x, y, present, valid, cutoff,
        )
        alpha = tl.where(positions[:, None] < last[None, :], alpha, 0.0)
        decay = 1.0 - alpha
        prior = transmission[None, :] / tl.associative_scan(decay, 0, _multiply)
        weights = alpha * prior
        coeff_offsets = ids[:, None] * channels + ch[None, :]
        coeff_mask = present[:, None] & (ch[None, :] < channels)
        coefficients = tl.load(features + coeff_offsets, coeff_mask, other=0.0)
        projected_loss = tl.sum(coefficients[:, None, :] * gradient[None, :, :], axis=2)
        terms = weights * projected_loss
        suffix = future[None, :] + (tl.cumsum(terms, axis=0) - terms)
        grad_alpha = tl.where(alpha > 0, prior * projected_loss - suffix / decay, 0.0)
        contribution = grad_alpha * opacity[:, None] * falloff

        grad_x = -contribution * (a[:, None] * dx + b[:, None] * dy)
        grad_y = -contribution * (b[:, None] * dx + c[:, None] * dy)
        tl.atomic_add(center_grad + ids * 2, tl.sum(grad_x, 1), present, sem="relaxed")
        tl.atomic_add(center_grad + ids * 2 + 1, tl.sum(grad_y, 1), present, sem="relaxed")
        if use_absolute:
            tl.atomic_add(abs_grad + ids * 2, tl.sum(tl.abs(grad_x), 1), present, sem="relaxed")
            tl.atomic_add(abs_grad + ids * 2 + 1, tl.sum(tl.abs(grad_y), 1), present, sem="relaxed")
        tl.atomic_add(shape_grad + ids * 4, tl.sum(-0.5 * contribution * dx * dx, 1), present, sem="relaxed")
        tl.atomic_add(shape_grad + ids * 4 + 1, tl.sum(-contribution * dx * dy, 1), present, sem="relaxed")
        tl.atomic_add(shape_grad + ids * 4 + 2, tl.sum(-0.5 * contribution * dy * dy, 1), present, sem="relaxed")
        tl.atomic_add(shape_grad + ids * 4 + 3, tl.sum(grad_alpha * falloff, 1), present, sem="relaxed")

        value_grad = weights[:, :, None] * gradient[None, :, :]
        if ray_regularization:
            # RCC supplies a direct color adjoint. It does not change the alpha adjoint.
            rgb = (ch >= 4) & (ch < 7)
            diff = coefficients[:, None, :] - final_color[None, :, :]
            value_grad += tl.where(rgb[None, None, :], ray_weight * weights[:, :, None] * diff, 0.0)
        tl.atomic_add(feature_grad + coeff_offsets, tl.sum(value_grad, 1), coeff_mask, sem="relaxed")
        future += tl.sum(terms, axis=0)
        transmission = tl.max(prior, axis=0)
        stop = begin


class TileRaster(torch.autograd.Function):
    @staticmethod
    def forward(ctx, centers, absolute, shapes, features, background,
                offsets, sorted_ids, width, height, tile_size, cutoff, ray_weight, observe):
        channels = features.shape[1]
        image = features.new_empty((channels, height, width))
        transmission = features.new_empty((height, width))
        last = torch.empty_like(transmission, dtype=torch.int32)
        observed = torch.zeros_like(centers[:, 0], dtype=torch.int32)
        stride = triton.cdiv(width, tile_size)
        pixel_block = 32
        grid = (offsets.numel() - 1, tile_size ** 2 // pixel_block)
        layout = dict(width=width, height=height, stride=stride, tile_size=tile_size,
                      channels=channels, channel_block=triton.next_power_of_2(max(1, channels)),
                      pixel_block=pixel_block, group=16, num_warps=4)
        _forward[grid](centers, shapes, features, background, offsets, sorted_ids,
                       image, transmission, last, observed, cutoff, observe=observe, **layout)
        ctx.save_for_backward(centers, shapes, features, background, offsets,
                              sorted_ids, image, transmission, last)
        ctx.options = grid, layout, cutoff, ray_weight, absolute.requires_grad
        ctx.mark_non_differentiable(transmission, observed)
        return image, transmission, observed

    @staticmethod
    def backward(ctx, upstream, _transmission, _observed):
        centers, shapes, features, bg, offsets, ids, image, trans, last = ctx.saved_tensors
        grid, layout, cutoff, ray_weight, use_absolute = ctx.options
        grad_center = torch.zeros_like(centers)
        grad_absolute = torch.zeros_like(centers) if use_absolute else grad_center
        grad_shapes = torch.zeros_like(shapes)
        grad_features = torch.zeros_like(features)
        _backward[grid](centers, shapes, features, bg, offsets, ids, image, trans, last,
                        upstream.contiguous(), grad_center, grad_absolute, grad_shapes, grad_features,
                        cutoff, ray_weight, use_absolute=use_absolute,
                        ray_regularization=ray_weight > 0, **layout)
        return (grad_center, grad_absolute if use_absolute else None, grad_shapes, grad_features,
                None, None, None, None, None, None, None, None, None)
