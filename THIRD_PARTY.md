# Source and dependency notes

SplatForge's original code is distributed under the PolyForm Noncommercial
License 1.0.0, including its code in the Studio native sources and standalone
CUDA companion. The gsplat-derived portions of csrc/rasterize_unbiased_aux.cu
retain Apache-2.0 in both locations. See [LICENSE](LICENSE) for the scope of
each license.

External renderers, model weights, datasets, and runtime environments are
installed or obtained separately.

| Component | Integration boundary |
| --- | --- |
| PyTorch, PyYAML, jsonschema | Base Python dependencies, installed separately |
| NumPy, SciPy, Pillow | Studio dependencies, installed separately |
| plyfile, Triton | PLY I/O and the optional AmbiSuR TNT CUDA runtime, installed separately |
| Open3D | Optional voxel TSDF backend, installed separately |
| pybind11 | BSD-3-Clause; build dependency of the optional owned CPU geometry extension |
| CuPy, NVIDIA CUDA runtime | Optional CUDA clipping launch/memory integration; installed separately, not bundled |
| `Mollylulu/gsplat_radegs` | Optional RaDe-GS backend at `23b0f82551a938a05b5b99df06edf220b9305a51`; not vendored |
| `nerfstudio-project/gsplat` | PGSR and Unbiased Surfel renderer dependency at `6f378361f32ba4f1be86f65ae0db4948efb37dd5`, installed separately |
| PAGaS, 2DGS, SOF, GGGS and QGS | Native implementations use Studio and PyTorch. Explicit author comparison backends require the respective checkouts, extensions and runtime environments. |
| SoftGS | Native chart construction and deformation use NumPy, SciPy, PyTorch and plyfile. Camera-based TSDF fusion also uses Open3D. The `softgs` comparison backend requires the external SoftGS package. |
| SuGaR and GSDF | Native mesh-bound and joint SDF training use Studio and PyTorch. Author comparison backends use the respective SuGaR or GSDF environments. |
| GOF and MILo | The Studio recipes use PyTorch for rendering and field evaluation, and SciPy for tetrahedralization. Source comparisons use external checkouts. |
| Depth Anything 3 | Optional external prior-generation integration; SDK and weights are not bundled |

The source tree records method references in `provenance/surface_methods.json`
and describes measured behavior in `docs/studio/PUBLIC_GUIDE.md`. Both files
are installed under `share/splatforge` as `surface_methods.json` and
`PUBLIC_GUIDE.md`.

The default AmbiSuR, GOF, PGSR and Unbiased recipes use the runtime
dependencies described above. The Studio companion sources
live under `splatforge/studio/native_source/` and retain their own LICENSE,
NOTICE and csrc/NOTICE. The companion's source policy permits the published
papers and the gsplat implementation. It excludes the PGSR and Unbiased
Surfel author implementations and source-derived translations. The wheel's
native_source NOTICE identifies the scope of the physical-refinement and
physical-ordering prototype attributions.

AmbiSuR TNT uses a trainer, Gaussian renderer and TSDF workflow implemented in
SplatForge and PhotoAtlas. Its scene presets follow the published Tanks and
Temples recipe. The package includes Triton kernels written for this
implementation. [AmbiSuR paper](https://proceedings.mlr.press/v306/li26iz.html) · [Upstream TNT recipe](https://github.com/Fictionarry/AmbiSuR/blob/main/scripts/run_tnt.py)
VCR-GauS uses SplatForge's native CUDA rasterizer. The VCR-GauS author code and
its rasterizer fork are outside the source distribution and runtime.

The native PAGaS recipe implements pixel-aligned depth optimization and
multi-view forward splatting in Studio. The optional comparison recipe uses
the author's trainer and patched gsplat. [PAGaS source and terms](https://github.com/UZ-SLAMLab/pagas)

The release comparison used the author repositories to inspect algorithm
and training behavior. Selected checks ran author functions or compiled
kernels in separate environments. The installed guide gives the measured
scope for each method.
[2DGS](https://github.com/hbb1/2d-gaussian-splatting) · [SOF](https://github.com/r4dl/SOF) · [GGGS](https://github.com/HKUST-SAIL/Gaussian-Splatting-with-Stochastic-Solids) · [QGS](https://github.com/will-zzy/QGS) · [SoftGS](https://github.com/KCBtheone/SoftGS) · [SuGaR](https://github.com/Anttwo/SuGaR) · [GSDF](https://github.com/city-super/GSDF)
[GOF](https://github.com/autonomousvision/gaussian-opacity-fields) · [MILo](https://github.com/Anttwo/MILo)

The main distribution contains optional CUDA source written for SplatForge.
The optional CPU mesh processing provider is also owned SplatForge source.
It uses NumPy/SciPy and build-time pybind11. MeshLib and CGAL are not runtime,
header or link dependencies of that provider. This describes the mesh module,
not every dependency installed in an unrelated reconstruction environment.
The companion includes its own optional extension source. Native builds and
their toolchains remain environment-specific; the wheel is not a prebuilt GPU
environment.
