"""Boundary tests for the separately requested AmbiSuR DTU readout."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from splatforge.studio.ambisur_export import AmbiSuRDTUExporter, _dominant_surface, _quantized_depth
from splatforge.studio.config import load_config


def test_dtu_discrete_depth_and_camera_mask(tmp_path):
    image = tmp_path / "dtu.png"
    rgba = np.full((2, 4, 4), 255, dtype=np.uint8)
    rgba[0, :2, 3] = [127, 128]
    Image.fromarray(rgba).save(image)
    z = np.array([[1.2, 1.2349, 5.01, -1.], [0., .0009, 4.9997, 5.]], dtype=np.float32)
    encoded = _quantized_depth(z, image)
    assert encoded.dtype == np.uint16
    assert encoded.tolist() == [[0, 1234, 0, 0], [0, 0, 4999, 5000]]
    z[0, 1] = np.nan
    with pytest.raises(FloatingPointError):
        _quantized_depth(z, image)


def test_dtu_largest_surface_and_empty_guard():
    seen = []
    labels = np.repeat(np.arange(3), [53, 50, 51])
    mesh = SimpleNamespace(
        cluster_connected_triangles=lambda: (labels, [53, 50, 51], [1., 3., 4.]),
        remove_triangles_by_mask=lambda mask: seen.append(np.count_nonzero(~mask)),
        remove_unreferenced_vertices=lambda: seen.append("vertices"),
        remove_degenerate_triangles=lambda: seen.append("degenerate"),
    )
    assert _dominant_surface(mesh) == 3
    assert seen == [53, "vertices", "degenerate"]
    for sizes in ([], [48, 49]):
        mesh.cluster_connected_triangles = lambda: ([], sizes, [])
        with pytest.raises(ValueError, match="at least 50"):
            _dominant_surface(mesh)


def test_dtu_export_is_opt_in_and_bound_to_training():
    default = load_config(method="ambisur", overrides=["data.source=fixture"])
    assert default.export.kind == "method" and default.export.voxel_size == .004
    custom = load_config(method="ambisur", overrides=["data.source=fixture", "author_recipe=true",
                         "render.backend=cuda-ambisur-shared", "export.kind=ambisur-dtu"])
    writer = AmbiSuRDTUExporter()
    with pytest.raises(ValueError, match="author training"):
        writer.export(SimpleNamespace(config=default), None, custom.export)
    with pytest.raises(ValueError, match="author training"):
        writer.export(SimpleNamespace(config=custom), None, default.export)
    pipeline = SimpleNamespace(config=custom, renderer=SimpleNamespace(shared_ambiguity=True),
                               data=SimpleNamespace(train_indices=[0]))
    with pytest.raises(ValueError, match="49"):
        writer.export(pipeline, None, custom.export)


def test_dtu_exporter_is_separate_from_studio():
    from splatforge.studio.exporters import TSDFExporter, exporters

    assert exporters.get("tsdf") is TSDFExporter
    assert exporters.get("ambisur-dtu") is AmbiSuRDTUExporter


def test_dtu_requires_paired_renderer_and_update_rule():
    from splatforge.gaussian import SurfaceOperators
    from splatforge.studio.ambisur_recipe import AmbiSuRDTURenderer
    from splatforge.studio.methods.ambisur import AmbiSuR
    from splatforge.studio.renderers import make_renderer

    source = ["data.source=fixture"]
    backend = ["render.backend=cuda-ambisur-shared"]
    recipe = ["author_recipe=true"]
    for partial in (backend, recipe):
        with pytest.raises(ValueError, match="requires"):
            load_config(method="ambisur", overrides=source + partial)
    cfg = load_config(method="ambisur", overrides=source + backend + recipe)
    assert cfg.model.paper_sh_lr_split and cfg.loss.multiview == 1
    assert cfg.loss.normal == .015 and cfg.densify.start == 600
    assert isinstance(make_renderer(cfg.render, AmbiSuR(cfg), SurfaceOperators()), AmbiSuRDTURenderer)
