"""Depth reprojection and patch sampling kernels from the PhotoAtlas accelerator."""

import torch
import triton
import triton.language as tl


@triton.jit
def _row(x, y, z, matrix):
    return (
        x * tl.load(matrix) + y * tl.load(matrix + 3) + z * tl.load(matrix + 6),
        x * tl.load(matrix + 1) + y * tl.load(matrix + 4) + z * tl.load(matrix + 7),
        x * tl.load(matrix + 2) + y * tl.load(matrix + 5) + z * tl.load(matrix + 8),
    )


@triton.jit
def _row_transpose(x, y, z, matrix):
    return (
        x * tl.load(matrix) + y * tl.load(matrix + 1) + z * tl.load(matrix + 2),
        x * tl.load(matrix + 3) + y * tl.load(matrix + 4) + z * tl.load(matrix + 5),
        x * tl.load(matrix + 6) + y * tl.load(matrix + 7) + z * tl.load(matrix + 8),
    )


@triton.jit
def _between(x, y, z, source, target):
    # Native source R/T and target world_view_transform are separate inputs.
    x, y, z = _row(x - tl.load(source + 9), y - tl.load(source + 10),
                   z - tl.load(source + 11), source)
    x, y, z = _row(x, y, z, target + 12)
    return x + tl.load(target + 21), y + tl.load(target + 22), z + tl.load(target + 23)


@triton.jit
def _border_sample(depth, x, y, live, width: tl.constexpr, height: tl.constexpr):
    # Match align_corners=True, including the normalized-coordinate round trip.
    x = (tl.math.div_rn(x, (width - 1) / 2.0) - 1.0 + 1.0) * 0.5 * (width - 1)
    y = (tl.math.div_rn(y, (height - 1) / 2.0) - 1.0 + 1.0) * 0.5 * (height - 1)
    interior_x = (x > 0) & (x < width - 1)
    interior_y = (y > 0) & (y < height - 1)
    x = tl.minimum(tl.maximum(tl.where(x == x, x, 0.0), 0.0), width - 1)
    y = tl.minimum(tl.maximum(tl.where(y == y, y, 0.0), 0.0), height - 1)
    x0, y0 = tl.math.floor(x).to(tl.int32), tl.math.floor(y).to(tl.int32)
    x1, y1 = tl.minimum(x0 + 1, width - 1), tl.minimum(y0 + 1, height - 1)
    dx, dy = x - x0, y - y0
    i00, i10, i01, i11 = y0 * width + x0, y0 * width + x1, y1 * width + x0, y1 * width + x1
    a = tl.load(depth + i00, live, 0.0)
    b = tl.load(depth + i10, live, 0.0)
    c = tl.load(depth + i01, live, 0.0)
    d = tl.load(depth + i11, live, 0.0)
    wa, wb, wc, wd = (1.0 - dx) * (1.0 - dy), dx * (1.0 - dy), (1.0 - dx) * dy, dx * dy
    value = a * wa + b * wb + c * wc + d * wd
    sx = tl.where(interior_x, (b - a) * (1.0 - dy) + (d - c) * dy, 0.0)
    sy = tl.where(interior_y, (c - a) * (1.0 - dx) + (d - b) * dx, 0.0)
    return value, sx, sy, i00, i10, i01, i11, wa, wb, wc, wd


@triton.jit
def _state(reference_depth, neighbor_depth, reference, neighbor, index, live,
           width: tl.constexpr, neighbor_width: tl.constexpr, neighbor_height: tl.constexpr):
    x, y = (index % width).to(tl.float32), (index // width).to(tl.float32)
    fx, fy = tl.load(reference + 24), tl.load(reference + 25)
    cx, cy = tl.load(reference + 26), tl.load(reference + 27)
    rx, ry = tl.math.div_rn(x - cx, fx), tl.math.div_rn(y - cy, fy)
    depth = tl.load(reference_depth + index, live, 0.0)
    nx, ny, nz = _between(rx * depth, ry * depth, depth, reference, neighbor)
    nz_safe = tl.where(nz <= 0.001, 0.001, nz)
    tx = tl.math.div_rn(nx * tl.load(neighbor + 24), nz_safe) + tl.load(neighbor + 26)
    ty = tl.math.div_rn(ny * tl.load(neighbor + 25), nz_safe) + tl.load(neighbor + 27)
    valid = (tx > 0) & (tx < neighbor_width) & (ty > 0) & (ty < neighbor_height) & (nz_safe > 0.1)
    sampled, sx, sy, i00, i10, i01, i11, wa, wb, wc, wd = _border_sample(
        neighbor_depth, tx, ty, live, neighbor_width, neighbor_height)
    ur, vr = tl.math.div_rn(nx, nz_safe), tl.math.div_rn(ny, nz_safe)
    px, py, pz = _between(ur * sampled, vr * sampled, sampled, neighbor, reference)
    pz_safe = tl.where(pz <= 0.001, 0.001, pz)
    ex = tl.math.div_rn(px * fx, pz_safe) + cx - x
    ey = tl.math.div_rn(py * fy, pz_safe) + cy - y
    error = tl.math.sqrt(ex * ex + ey * ey)
    return (x, y, rx, ry, ur, vr, nz, nz_safe, px, py, pz, pz_safe, ex, ey, error, valid,
            sampled, sx, sy, i00, i10, i01, i11, wa, wb, wc, wd)


@triton.jit
def _backward(reference_depth, neighbor_depth, reference, neighbor, upstream, g_reference, g_neighbor,
              count, width: tl.constexpr, neighbor_width: tl.constexpr,
              neighbor_height: tl.constexpr, block: tl.constexpr, vector: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    live = index < count
    if vector:
        g_ex = tl.load(upstream + 2 * index, live, 0.0)
        g_ey = tl.load(upstream + 2 * index + 1, live, 0.0)
        active = live & ((g_ex != 0) | (g_ey != 0))
    else:
        grad = tl.load(upstream + index, live, 0.0)
        active = live & (grad != 0)
    (_, _, rx, ry, ur, vr, nz, nz_safe, px, py, pz, pz_safe, ex, ey, error, _,
     sampled, sx, sy, i00, i10, i01, i11, wa, wb, wc, wd) = _state(
        reference_depth, neighbor_depth, reference, neighbor, index, active,
        width, neighbor_width, neighbor_height,
    )
    if not vector:
        norm_grad = tl.where(error > 0, tl.math.div_rn(grad, error), 0.0)
        g_ex, g_ey = norm_grad * ex, norm_grad * ey
    gx = tl.math.div_rn(g_ex * tl.load(reference + 24), pz_safe)
    gy = tl.math.div_rn(g_ey * tl.load(reference + 25), pz_safe)
    gz = tl.where(pz > 0.001, -tl.math.div_rn(gx * px + gy * py, pz_safe), 0.0)
    gx, gy, gz = _row_transpose(gx, gy, gz, reference + 12)
    gx, gy, gz = _row_transpose(gx, gy, gz, neighbor)
    g_sampled = gx * ur + gy * vr + gz

    du = gx * sampled + g_sampled * sx * tl.load(neighbor + 24)
    dv = gy * sampled + g_sampled * sy * tl.load(neighbor + 25)
    dx, dy = tl.math.div_rn(du, nz_safe), tl.math.div_rn(dv, nz_safe)
    dz = tl.where(nz > 0.001, -(dx * ur + dy * vr), 0.0)
    dx, dy, dz = _row_transpose(dx, dy, dz, neighbor + 12)
    dx, dy, dz = _row_transpose(dx, dy, dz, reference)
    tl.store(g_reference + index, tl.where(active, dx * rx + dy * ry + dz, 0.0), live)
    tl.atomic_add(g_neighbor + i00, g_sampled * wa, active & (wa > 0), sem="relaxed")
    tl.atomic_add(g_neighbor + i10, g_sampled * wb, active & (wb > 0), sem="relaxed")
    tl.atomic_add(g_neighbor + i01, g_sampled * wc, active & (wc > 0), sem="relaxed")
    tl.atomic_add(g_neighbor + i11, g_sampled * wd, active & (wd > 0), sem="relaxed")


def _launch_geometry(first, second, vector):
    height, width = first.shape[-2:]
    count = height * width
    block = 256
    return (triton.cdiv(count, block),), (count, width, second.shape[-1], second.shape[-2], block, vector)


def _depth_gradients(ctx, grad_residual):
    first, second, reference, neighbor = ctx.saved_tensors
    g_reference = torch.empty_like(first)
    g_neighbor = torch.zeros_like(second)
    _backward[ctx.grid](first, second, reference, neighbor, grad_residual.contiguous(),
                        g_reference, g_neighbor, *ctx.launch)
    return g_reference, g_neighbor


class _NativeResidualGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, residual, first, second, reference, neighbor):
        ctx.grid, ctx.launch = _launch_geometry(first, second, vector=True)
        ctx.save_for_backward(first, second, reference, neighbor)
        return residual

    @staticmethod
    def backward(ctx, grad_residual):
        g_reference, g_neighbor = _depth_gradients(ctx, grad_residual)
        return None, g_reference, g_neighbor, None, None


@triton.jit
def _bilinear(gray, x, y, live, src_w: tl.constexpr, src_h: tl.constexpr,
              dst_w: tl.constexpr, dst_h: tl.constexpr):
    # Match grid_sample's align_corners=True and zero padding. The training
    # code normalizes with the reference dimensions even for the target view.
    x = ((2.0 * x / (src_w - 1) - 1.0 + 1.0) * 0.5) * (dst_w - 1)
    y = ((2.0 * y / (src_h - 1) - 1.0 + 1.0) * 0.5) * (dst_h - 1)
    valid = live & (x >= -1.0) & (x < dst_w) & (y >= -1.0) & (y < dst_h)
    x, y = tl.where(valid, x, -2.0), tl.where(valid, y, -2.0)
    ix, iy = tl.math.floor(x).to(tl.int32), tl.math.floor(y).to(tl.int32)
    dx, dy = x - ix, y - iy
    left, right = (ix >= 0), (ix + 1 < dst_w)
    top, bottom = (iy >= 0), (iy + 1 < dst_h)
    ptr = gray + iy * dst_w + ix
    a = tl.load(ptr, valid & left & top, 0)
    b = tl.load(ptr + 1, valid & right & top, 0)
    c = tl.load(ptr + dst_w, valid & left & bottom, 0)
    d = tl.load(ptr + dst_w + 1, valid & right & bottom, 0)
    value = a * (1.0 - dx) * (1.0 - dy) + b * dx * (1.0 - dy) + c * (1.0 - dx) * dy + d * dx * dy
    grad_x = ((b - a) * (1.0 - dy) + (d - c) * dy) * ((dst_w - 1) / (src_w - 1))
    grad_y = ((c - a) * (1.0 - dx) + (d - b) * dx) * ((dst_h - 1) / (src_h - 1))
    return value, grad_x, grad_y, valid


@triton.jit
def _sample_reference(patches, gray, output, count, width: tl.constexpr, height: tl.constexpr,
                      block_size: tl.constexpr):
    index = tl.program_id(0) * block_size + tl.arange(0, block_size)
    live = index < count
    x = tl.load(patches + 2 * index, live, 0.0)
    y = tl.load(patches + 2 * index + 1, live, 0.0)
    values, _, _, _ = _bilinear(gray, x, y, live, width, height, width, height)
    tl.store(output + index, values, live)


def sample_reference(patches, gray):
    """Sample the reference grayscale image at the existing patch coordinates."""
    output = patches.new_empty(patches.shape[:2])
    count = output.numel()
    if count:
        height, width = gray.shape[-2:]
        block_size = 256
        grid = (triton.cdiv(count, block_size),)
        _sample_reference[grid](patches.contiguous(), gray.contiguous(), output, count,
                                width, height, block_size)
    return output


@triton.jit
def _project(homography, patches, rows, lanes, live, patch_count: tl.constexpr):
    pixel = patches + 2 * (rows[:, None] * patch_count + lanes[None, :])
    u = tl.load(pixel, live, 0.0)
    v = tl.load(pixel + 1, live, 0.0)
    matrix = homography + 9 * rows[:, None]
    x = tl.math.fma(tl.load(matrix + 1), v, tl.load(matrix) * u) + tl.load(matrix + 2)
    y = tl.math.fma(tl.load(matrix + 4), v, tl.load(matrix + 3) * u) + tl.load(matrix + 5)
    z = tl.math.fma(tl.load(matrix + 7), v, tl.load(matrix + 6) * u) + tl.load(matrix + 8)
    depth = z + 1.0e-10
    return tl.math.div_rn(x, depth), tl.math.div_rn(y, depth), depth, u, v


@triton.jit
def _sample_patches(homography, patches, gray, output, count,
                    patch_count: tl.constexpr, ref_width: tl.constexpr, ref_height: tl.constexpr,
                    width: tl.constexpr, height: tl.constexpr, block_patch: tl.constexpr,
                    block_rows: tl.constexpr):
    rows = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    lanes = tl.arange(0, block_patch)
    live = (rows[:, None] < count) & (lanes[None, :] < patch_count)
    safe_rows = tl.minimum(rows, count - 1)
    x, y, _, _, _ = _project(homography, patches, safe_rows, lanes, live, patch_count)
    values, _, _, _ = _bilinear(gray, x, y, live, ref_width, ref_height, width, height)
    tl.store(output + rows[:, None] * patch_count + lanes[None, :], values, live)


@triton.jit
def _sample_patches_backward(homography, patches, gray, upstream, gradient, count,
                             patch_count: tl.constexpr, ref_width: tl.constexpr, ref_height: tl.constexpr,
                             width: tl.constexpr, height: tl.constexpr, block_patch: tl.constexpr,
                             block_rows: tl.constexpr):
    rows = tl.program_id(0) * block_rows + tl.arange(0, block_rows)
    lanes = tl.arange(0, block_patch)
    live = (rows[:, None] < count) & (lanes[None, :] < patch_count)
    safe_rows = tl.minimum(rows, count - 1)
    x, y, depth, u, v = _project(homography, patches, safe_rows, lanes, live, patch_count)
    _, grad_x, grad_y, valid = _bilinear(gray, x, y, live, ref_width, ref_height, width, height)
    grad = tl.load(upstream + rows[:, None] * patch_count + lanes[None, :], live, 0.0)
    gx = tl.where(valid, tl.math.div_rn(grad * grad_x, depth), 0.0)
    gy = tl.where(valid, tl.math.div_rn(grad * grad_y, depth), 0.0)
    gz = tl.where(valid, -(gx * x + gy * y), 0.0)
    out = gradient + 9 * rows
    for row in tl.static_range(3):
        component = gx if row == 0 else gy if row == 1 else gz
        tl.store(out + 3 * row, tl.sum(component * u, 1), rows < count)
        tl.store(out + 3 * row + 1, tl.sum(component * v, 1), rows < count)
        tl.store(out + 3 * row + 2, tl.sum(component, 1), rows < count)


class _PatchSampling(torch.autograd.Function):
    @staticmethod
    def forward(ctx, homography, patches, gray, ref_width, ref_height):
        count, patch_count, _ = patches.shape
        output = patches.new_empty((count, patch_count))
        block_rows = 4
        ctx.launch = (count, patch_count, ref_width, ref_height, gray.shape[-1], gray.shape[-2],
                      triton.next_power_of_2(patch_count), block_rows)
        ctx.grid = (triton.cdiv(count, block_rows),)
        ctx.save_for_backward(homography, patches, gray)
        _sample_patches[ctx.grid](homography, patches, gray, output, *ctx.launch)
        return output

    @staticmethod
    def backward(ctx, upstream):
        homography, patches, gray = ctx.saved_tensors
        gradient = torch.empty_like(homography)
        _sample_patches_backward[ctx.grid](homography, patches, gray, upstream.contiguous(), gradient,
                                           *ctx.launch)
        return gradient, None, None, None, None


def sample(homography, patches, gray, ref_width, ref_height):
    """Sample fixed target pixels and differentiate only the input homographies."""
    return _PatchSampling.apply(homography.contiguous(), patches.contiguous(), gray.contiguous(),
                                ref_width, ref_height)
