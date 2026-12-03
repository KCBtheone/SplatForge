"""Isolated SuGaR refinement with a differentiable Studio mesh binding."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace


def _bound_centers(vertices, faces, weights):
    """Map per-face barycentric coordinates to the current mesh triangles."""
    return (weights @ vertices[faces]).reshape(-1, 3)


def _train(payload, destination):
    import open3d
    import torch

    from sugar_trainers import refine

    data, train = payload["data"], payload["train"]
    use_studio = payload["render"]["binding"] == "studio"
    device = int(train["device"].partition(":")[2] or "0")
    surface = Path(data["surface"])
    run_model = None

    class StudioSuGaR(refine.SuGaR):
        def __init__(self, *args, **kwargs):
            nonlocal run_model
            mesh = kwargs["surface_mesh_to_bind"]
            if not mesh.has_vertex_colors():
                mesh.paint_uniform_color((0.5, 0.5, 0.5))
            super().__init__(*args, **kwargs)
            run_model = self

        @property
        def points(self):
            if use_studio and self.binded_to_surface_mesh:
                return _bound_centers(self._points, self._surface_mesh_faces, self.surface_triangle_bary_coords[..., 0])
            return super().points

    refine.SuGaR = StudioSuGaR
    mesh = open3d.io.read_triangle_mesh(str(surface))
    if mesh.is_empty() or not mesh.has_triangles():
        raise ValueError("SuGaR requires a nonempty triangle mesh")

    training = destination / "training"
    training.mkdir()
    os.chdir(training)
    ckpt = refine.refined_training(SimpleNamespace(
        scene_path=Path(data["source"]).as_posix(),
        checkpoint_path=Path(data["checkpoint"]).as_posix() + "/",
        iteration_to_load=data["initial_iteration"], mesh_path=surface.as_posix(),
        output_dir="model", normal_consistency_factor=0.1,
        gaussians_per_triangle=data["gaussians_per_triangle"], n_vertices_in_fg=len(mesh.vertices),
        refinement_iterations=train["steps"], bboxmin=None, bboxmax=None,
        eval=False, white_background=False, gpu=device, export_ply=False,
    ))
    if run_model is None or not run_model.binded_to_surface_mesh or not Path(ckpt).is_file():
        raise RuntimeError("SuGaR did not complete mesh-bound optimization")
    with torch.no_grad():
        if not run_model.points.isfinite().all():
            raise RuntimeError("SuGaR produced non-finite mesh-bound Gaussian centers")
        gaussians = refine.convert_refined_sugar_into_gaussians(run_model)
        temporary = destination / "gaussians.tmp.ply"
        gaussians.save_ply(str(temporary))
        temporary.replace(destination / "gaussians.ply")


if __name__ == "__main__":
    serialized, directory = sys.argv[1:]
    payload = json.loads(serialized)
    sys.path.insert(0, payload["data"]["source_root"])
    _train(payload, Path(directory))
