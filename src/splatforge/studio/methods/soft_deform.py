"""Bicubic source charts and a reusable hard-control Gaussian deformation."""

from math import prod
from zipfile import BadZipFile, ZipFile

import numpy as np
from plyfile import PlyData
from scipy import linalg
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def _fields(rows, names):
    return np.column_stack([rows[n] for n in names]).astype(np.float64)


def _model(path):
    ply = PlyData.read(path)
    rows = ply["vertex"].data
    p = _fields(rows, "xyz")
    logs = _fields(rows, [f"scale_{i}" for i in range(3)])
    q = _fields(rows, [f"rot_{i}" for i in (1, 2, 3, 0)])
    if not np.isfinite(np.column_stack((p, logs, q, rows["opacity"]))).all():
        raise ValueError("Nonfinite source Gaussian")
    return ply, p, logs, Rotation.from_quat(q).as_matrix()


def _controls(path):
    x = np.asarray(np.load(path, allow_pickle=False), dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
        raise ValueError("Controls must be a finite N by 3 array")
    return x


def _bern(x):
    a = 1 - x
    return np.stack((a**3, 3 * x * a * a, 3 * x * x * a, x**3), -1)


def _patch(uv):
    return (_bern(uv[..., 0])[..., :, None] * _bern(uv[..., 1])[..., None, :]).reshape(
        *uv.shape[:-1], 16
    )


class Atlas:
    def __init__(self, samples, faces, *, device="cpu"):
        span = np.linalg.norm(np.ptp(samples, axis=0))
        if span <= 0:
            raise ValueError("Source surface has no extent")
        width = span / 6
        triangles = samples[faces]
        face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        normals = np.zeros_like(samples, dtype=np.float64)
        for corner in faces.T:
            np.add.at(normals, corner, face_normals)
        # Isolated vertices supply no surface orientation.
        used = np.linalg.norm(normals, axis=1) > 0
        if not used.any():
            raise ValueError("Source mesh supplies no oriented chart")
        samples, normals = samples[used], normals[used]
        cells = np.floor((samples - samples.min(0)) / width + 0.5)
        _, which, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        centroids = np.zeros((len(counts), 3))
        np.add.at(centroids, which, samples)
        tree = cKDTree(samples)
        ids = np.unique(tree.query(centroids / counts[:, None])[1])
        self.center = samples[ids]
        self.radius = 4 * width
        normal = normals[ids] / np.linalg.norm(normals[ids], axis=1, keepdims=True)
        # Project the least-aligned negative coordinate axis into each tangent plane.
        axis_index = np.argmin(np.abs(normal), axis=1)
        component = np.take_along_axis(normal, axis_index[:, None], axis=1)
        bitangent = normal * component - np.eye(3)[axis_index]
        bitangent /= np.linalg.norm(bitangent, axis=1, keepdims=True)
        self.frames = np.stack((np.cross(bitangent, normal), bitangent, normal), axis=-1)
        neighborhoods = tree.query_ball_point(self.center, 1.5 * width)
        sparse = [row for row, group in enumerate(neighborhoods) if len(group) < 16]
        if sparse:
            nearest = tree.query(self.center[sparse], k=min(64, len(samples)))[1]
            for row, group in zip(sparse, nearest):
                neighborhoods[row] = group
        coeff = []
        for c, frame, neighbors in zip(self.center, self.frames, neighborhoods):
            local = samples[neighbors] - c
            uvh = local @ frame
            A = _patch(0.5 + uvh[:, :2] / (2 * self.radius))
            height = np.linalg.lstsq(A, uvh[:, 2], rcond=None)[0]
            coeff.append(height)
        self.height = np.stack(coeff)
        self._cuda_charts = None
        if device != "cpu":
            import torch

            self._cuda_charts = tuple(
                torch.as_tensor(array, device=device, dtype=torch.float64).contiguous()
                for array in (self.center, self.frames, self.height)
            )

    def basis(self, points):
        if self._cuda_charts is not None:
            from ..native_kernels import chart_basis

            return chart_basis(points, *self._cuda_charts, self.radius)
        rel = points[:, None] - self.center
        q = np.linalg.norm(rel, axis=-1) / self.radius
        w = np.maximum(1 - q, 0) ** 4 * (1 + 4 * q)
        total = w.sum(-1, keepdims=True)
        if np.any(total < 1e-14):
            raise ValueError(
                "Source charts do not cover the requested geometry or controls"
            )
        local = np.einsum("pci,cij->pcj", rel, self.frames)
        bicubic = _patch(0.5 + local[..., :2] / (2 * self.radius))
        residual = (local[..., 2] - (bicubic * self.height).sum(-1)) / self.radius
        value = bicubic * (w / total)[..., None]
        return np.concatenate((value, value * residual[..., None]), -1).reshape(
            len(points), -1
        )


def _sites(config, centers, logs, opacity, controls):
    if config.measure:
        with np.load(config.measure, allow_pickle=False) as data:
            lo, width, cells, density = (
                data[k]
                for k in ("lower", "width", "spans", "source_cell_measure_density")
            )
        cells = np.broadcast_to(cells, (3,))
        density = density.reshape(-1)
        if (
            lo.shape != (3,)
            or width.shape != (3,)
            or cells.dtype.kind not in "iu"
            or not np.isfinite(lo).all()
            or not np.isfinite(width).all()
            or np.any(cells < 1)
            or np.any(width <= 0)
            or len(density) != np.prod(cells)
            or not np.isfinite(density).all()
            or np.any(density <= 0)
        ):
            raise ValueError("Invalid quadrature measure")
    else:
        cells = np.array(config.grid_cells)
        pts = np.vstack((centers, controls))
        lo, width = pts.min(0), np.ptp(pts, axis=0)
        if np.any(width <= 0):
            raise ValueError("Gaussian quadrature domain has no volume")
        log_area = np.logaddexp.reduce(logs.sum(-1, keepdims=True) - logs, axis=1)
        log_mass = log_area - np.logaddexp(0.0, -opacity)
        mass = np.exp(log_mass - log_mass.max())
        bins = np.clip(((centers - lo) * cells / width).astype(int), 0, cells - 1)
        density = np.bincount(
            np.ravel_multi_index(bins.T, cells),
            weights=mass,
            minlength=int(cells.prod()),
        )
        density = 0.01 + 0.99 * density / density.mean()
    bins = np.indices(tuple(cells)).reshape(3, -1).T
    node, weight = np.polynomial.legendre.leggauss(4)
    grid = np.indices((4, 4, 4)).reshape(3, -1).T
    points = lo + (bins[:, None] + (1 + node[grid]) / 2) * (width / cells)
    volume = np.tile((weight[grid] / 2).prod(axis=1), len(bins)) * np.prod(
        width / cells
    )
    return points.reshape(-1, 3), volume, volume * np.repeat(density, len(grid))


def _surface(config, model, device):
    from ...mesh.formats import read_mesh

    if config.surface:
        mesh = read_mesh(config.surface)
        points, faces = mesh.vertices, mesh.faces
    else:
        from .source_fusion import fuse

        points, faces = fuse(config.cameras, model, device)
    if not len(faces):
        raise ValueError("Source surface has no triangles")
    return points, faces


def build(config, destination):
    ply, p, logs, rotation = _model(config.data.source)
    controls = _controls(config.data.source_controls)
    affine = np.column_stack((np.ones(len(controls)), controls))
    if np.linalg.matrix_rank(affine) != 4:
        raise ValueError("Controls must span three dimensions")
    chart_device = config.train.device if config.render.native_cuda else "cpu"
    atlas = Atlas(
        *_surface(config.data, (ply, p, logs, rotation), config.train.device),
        device=chart_device,
    )
    axes = rotation * np.exp(logs)[:, None]
    x, volume, weight = _sites(
        config.data, p, logs, ply["vertex"].data["opacity"], controls
    )
    # Work on the observable subspace of the quadrature mass matrix. The
    # four affine modes are treated exactly and incur zero bending energy.
    h = atlas.radius * 1e-3
    dirs = np.eye(3) * h
    b = atlas.basis(x)
    weighted = b * np.sqrt(volume[:, None])
    norm = np.linalg.norm(weighted, axis=0)
    active = norm > 0
    _, sig, vt = linalg.svd(weighted[:, active] / norm[active], full_matrices=False)
    keep = sig > sig[0] * np.sqrt(1e-11)
    transform = np.zeros((len(norm), keep.sum()))
    transform[active] = vt[keep].T / (norm[active, None] * sig[keep])
    energy = np.zeros((keep.sum(), keep.sum()))
    for i, di in enumerate(dirs):
        for j, dj in enumerate(dirs[: i + 1]):
            if i == j:
                jet = atlas.basis(x + di) + atlas.basis(x - di) - 2 * b
            else:
                jet = (
                    atlas.basis(x + di + dj)
                    - atlas.basis(x + di - dj)
                    - atlas.basis(x - di + dj)
                    + atlas.basis(x - di - dj)
                ) * 0.25
            d = (jet @ transform) * (np.sqrt(weight) / h**2)[:, None]
            if config.train.device == "cpu":
                gram = d.T @ d
            else:
                import torch

                derivative = torch.from_numpy(d).to(config.train.device)
                gram = (derivative.T @ derivative).cpu().numpy()
            energy += (1 if i == j else 2) * gram
    trace = atlas.basis(controls) @ transform
    if np.linalg.matrix_rank(trace) < len(controls):
        raise ValueError("Controls cannot be distinguished by the source charts")
    # Scale the constrained bending problem before solving for all influences.
    # A final projection makes affine edits exact even after basis truncation.
    eq = np.sqrt(np.diag(energy)).clip(min=np.finfo(float).tiny)
    constraint = trace / eq
    row_norm = np.linalg.norm(constraint, axis=1)
    constraint /= row_norm[:, None]
    system = np.block([[energy / eq[:, None] / eq, constraint.T],
                       [constraint, np.zeros((len(controls), len(controls)))]])
    rhs = np.vstack((np.zeros((len(eq), len(controls))), np.diag(1 / row_norm)))
    coefficients = linalg.solve(system, rhs, assume_a="sym")[:len(eq)] / eq[:, None]
    linear = np.linalg.pinv(affine)
    response = transform @ coefficients @ (np.eye(len(controls)) - affine @ linear)

    def influence(at):
        return (
            atlas.basis(at) @ response
            + np.column_stack((np.ones(len(at)), at)) @ linear
        )

    def gradients(at):
        return np.stack(
            [(influence(at + e) - influence(at - e)) / (2 * h) for e in dirs], -1
        )

    if not np.allclose(influence(controls), np.eye(len(controls)), atol=1e-5):
        raise ValueError("Source operator missed its control constraints")
    # Storing the contracted response makes each edit independent of the solve.
    influence_rows, grad_rows, supports = [], [], []
    for start in range(0, len(p), 128):
        sl = slice(start, start + 128)
        influence_rows.append(influence(p[sl]))
        grad_rows.append(gradients(p[sl]))
    support_ids = np.linspace(0, len(p) - 1, min(512, len(p)), dtype=int)
    for start in range(0, len(support_ids), 64):
        ids = support_ids[start : start + 64]
        probe = np.concatenate(
            [p[ids] + s * axes[ids, :, a] for a in range(3) for s in (-3, 3)]
        )
        supports.append(gradients(probe))
    temp = destination.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(
            f,
            source=controls,
            centers=p,
            log_scales=logs,
            frames=rotation,
            opacity=ply["vertex"].data["opacity"],
            influence=np.concatenate(influence_rows),
            gradient=np.concatenate(grad_rows),
            support=np.concatenate(supports),
            charts=len(atlas.center),
        )
    temp.replace(destination)


def validate_operator(path):
    """Check the stored tensor layouts without loading a scene-sized operator into RAM."""
    shapes = {}
    message = f"Invalid SoftGS operator at {path}. Rebuild in a new output directory."
    try:
        with ZipFile(path) as archive:
            for name in ("source", "centers", "influence", "gradient", "support"):
                entry = archive.getinfo(f"{name}.npy")
                with archive.open(entry) as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        header = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        header = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise ValueError(f"Unsupported NPY format {version}")
                    shape, _, dtype = header
                    if (dtype.kind != "f" or not shape or min(shape) <= 0
                            or stream.tell() + prod(shape) * dtype.itemsize != entry.file_size):
                        raise ValueError(f"Invalid {name} tensor layout")
                    shapes[name] = shape
    except (OSError, BadZipFile, KeyError, EOFError, ValueError) as exc:
        raise ValueError(message) from exc

    points, controls = shapes["centers"][0], shapes["source"][0]
    if (shapes["source"] != (controls, 3) or shapes["centers"] != (points, 3)
            or shapes["influence"] != (points, controls)
            or shapes["gradient"] != (points, controls, 3)
            or shapes["support"][1:] != (controls, 3)):
        raise ValueError(message)


def _sh_basis(directions, degree):
    import torch
    from ...providers.torch.gaussian.reference import sh_color

    dirs = torch.as_tensor(directions.reshape(-1, 3), dtype=torch.float64)
    total = (degree + 1) ** 2
    columns = []
    for i in range(0, total, 3):
        block = dirs.new_zeros((total, 3))
        for j in range(min(3, total - i)):
            block[i + j, j] = 0.1
        columns.append(
            ((sh_color(block[None], dirs, degree=degree) - 0.5) * 10).numpy()
        )
    return np.concatenate(columns, -1)[:, :total].reshape(*directions.shape[:-1], total)


def edit(source, operator, target, output, *, device="cpu"):
    from .softgs import _color_rotation

    ply, p, logs, old_frame = _model(source)
    with np.load(operator, allow_pickle=False) as data:
        if data["centers"].shape != p.shape or not np.allclose(
            data["centers"], p, rtol=0, atol=1e-7
        ):
            raise ValueError("Source centers do not match this operator")
        for field, current in (
            ("log_scales", logs),
            ("frames", old_frame),
            ("opacity", ply["vertex"].data["opacity"]),
        ):
            if field in data and (
                data[field].shape != current.shape
                or not np.allclose(data[field], current, rtol=1e-6, atol=1e-7)
            ):
                raise ValueError(
                    f"Source Gaussian {field} changed after operator construction"
                )
        controls = _controls(target)
        if controls.shape != data["source"].shape:
            raise ValueError("Target control count must match the source")
        delta = controls - data["source"]
        influence, gradient, support_gradient = (data[key] for key in ("influence", "gradient", "support"))
        if device == "cpu":
            moved = p + influence @ delta
            jac = np.eye(3) + np.einsum("nkx,ky->nyx", gradient, delta)
            support = np.eye(3) + np.einsum("nkx,ky->nyx", support_gradient, delta)
        else:
            from ..native_kernels import apply_controls

            moved, jac, support = apply_controls(p, influence, gradient, support_gradient, delta, device)
    for matrices in (jac, support):
        if (
            not np.isfinite(matrices).all()
            or (np.linalg.det(matrices) <= 0).any()
            or (np.linalg.svd(matrices, compute_uv=False)[:, -1] <= 1e-4).any()
        ):
            raise ValueError("Edit folds or collapses source Gaussian support")
    rows = ply["vertex"].data
    for axis, values in zip("xyz", moved.T):
        rows[axis] = values
    mapping = jac @ old_frame
    biggest = logs.max(axis=1)
    left, radii, _ = np.linalg.svd(
        mapping * np.exp(logs - biggest[:, None])[:, None, :]
    )
    # The determinant fixes the final log-radius even for thin splats whose
    # smallest singular value vanishes at float64 precision.
    total = logs.sum(axis=1) + np.linalg.slogdet(mapping)[1]
    first = biggest + np.log(radii[:, 0])
    second = biggest + np.log(np.maximum(radii[:, 1], np.finfo(float).tiny))
    thin_line = radii[:, 1] < radii[:, 0] * 1e-10
    if thin_line.any():
        small = logs[thin_line].min(axis=1)
        dual = np.linalg.inv(mapping[thin_line]).transpose(0, 2, 1)
        axes, sv, _ = np.linalg.svd(
            dual * np.exp(small[:, None] - logs[thin_line])[:, None, :]
        )
        major = left[thin_line, :, 0]
        minor = axes[:, :, 0] - major * (axes[:, :, 0] * major).sum(
            axis=1, keepdims=True
        )
        minor /= np.linalg.norm(minor, axis=1, keepdims=True)
        left[thin_line] = np.stack((major, np.cross(minor, major), minor), axis=-1)
        second[thin_line] = (
            total[thin_line] - first[thin_line] - small + np.log(sv[:, 0])
        )
    new_logs = np.stack((first, second, total - first - second), axis=-1)
    left[:, :, -1] *= np.linalg.det(left)[:, None]
    quat = Rotation.from_matrix(left).as_quat()[:, [3, 0, 1, 2]]
    for i in range(3):
        rows[f"scale_{i}"] = new_logs[:, i]
    for i in range(4):
        rows[f"rot_{i}"] = quat[:, i]
    names = sorted(
        (n for n in rows.dtype.names if n.startswith("f_rest_")),
        key=lambda n: int(n[7:]),
    )
    if names:
        count = 1 + len(names) // 3
        degree = int(np.sqrt(count)) - 1
        if count != (degree + 1) ** 2 or degree > 3 or len(names) != 3 * (count - 1):
            raise ValueError("Unsupported SH layout")
        turns = np.arange(max(32, count * 3)) + 0.5
        z = 1 - 2 * turns / len(turns)
        phi = turns * np.pi * (3 - np.sqrt(5))
        dirs = np.stack(
            (np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z), -1
        )
        basis = np.linalg.pinv(_sh_basis(dirs, degree))
        color_frame = _color_rotation(jac, old_frame, logs)
        for start in range(0, len(p), 128):
            sl = slice(start, start + 128)
            rot = basis @ _sh_basis(dirs @ color_frame[sl], degree)
            coeff = _fields(rows[sl], names).reshape(-1, 3, count - 1)
            result = (coeff @ rot[:, 1:, 1:].transpose(0, 2, 1)).reshape(-1, len(names))
            for key, values in zip(names, result.T):
                rows[key][sl] = values
    temp = output.with_suffix(".ply.tmp")
    output.parent.mkdir(parents=True, exist_ok=True)
    ply.write(str(temp))
    temp.replace(output)
