# SplatForge

SplatForge provides geometry, rendering, and optimization operators for
Gaussian Splatting. Studio uses them in a shared workflow for training,
evaluation, and surface extraction.

[Download SplatForge v0.1.2](https://github.com/KCBtheone/SplatForge/releases/tag/v0.1.2).
The release includes a Python wheel and source distribution. See the
[Studio guide](docs/studio/PUBLIC_GUIDE.md) for method presets and inputs, and the
[CUDA setup guide](docs/releases/pgsr-preview.md) for PGSR and Unbiased Surfel.

## What we are building

| Layer | Purpose |
| --- | --- |
| **Operator library** | Reusable geometry, rendering, matching, and optimization building blocks with explicit contracts and independently testable implementations |
| **Research framework** | Shared scene loading, training, checkpoints, evaluation, visualization, and geometry export for exercising those building blocks |
| **Method recipes** | Concrete combinations of representations, renderers, losses, and training schedules that test and inform the abstractions |

The longer-term ambition is a reconstruction toolbox where a new method can
reuse existing infrastructure and contribute useful components back to the
library. Geometry GS is the starting point for building and testing it.

## From this prototype to a reconstruction toolbox

| Stage | Focus |
| --- | --- |
| **Now — feasibility** | Implement selected methods and operators, test their behavior, and explore which abstractions support reuse |
| **Next — framework and operator library** | Develop a usable GS research framework, a documented operator set, extension examples, and validated execution backends |
| **Later — broader reconstruction tooling** | Extend to additional GS methods, selected MVS components, and point-cloud and mesh processing |

These are development goals. The current prototype is the starting point.
See the [roadmap](docs/ROADMAP.md) for what each stage is intended to deliver.

## Framework architecture

SplatForge is a composable framework for geometry reconstruction. Method
recipes define the algorithm, a stage pipeline drives execution, and scene
representations carry state across stages. The recipe examples in the diagram
show the range of methods the design is intended to express.

[![SplatForge framework architecture](https://github.com/KCBtheone/SplatForge/releases/download/v0.0.1a2/splatforge-framework-architecture.png)](https://github.com/KCBtheone/SplatForge/releases/download/v0.0.1a2/splatforge-framework-architecture.png)

<details>
<summary>Mermaid source</summary>

```mermaid
flowchart TB
    EXP["Experiment / Configuration"] --> METHOD["Method Recipe"]
    METHOD --> PIPE["Stage Pipeline"]

    subgraph EXEC["Execution"]
        STAGE["Active Stage"] --> STEP["Stage Process / Step"]
        STEP --> EVENTS["Periodic / Conditional Events"]
        EVENTS --> STAGE
        STAGE -->|"transition"| NEXT["Next Stage"]
        NEXT --> STAGE
    end

    PIPE --> STAGE

    subgraph COMPONENTS["Reusable Components"]
        direction TB
        REP["Scene Representation"]
        RENDER["Rendering"]
        QUANTITY["Rendered / Geometric Quantities"]
        OBJ["Objectives / Loss"]
        OPT["Optimization"]
        UPDATE["Representation Update"]
        GEO["Geometry Extraction / Processing"]
        REP --> RENDER
        RENDER --> QUANTITY
        QUANTITY --> OBJ
        REP --> OBJ
        OBJ --> OPT
        OPT --> REP
        REP --> UPDATE
        UPDATE --> REP
        REP --> GEO
        QUANTITY --> GEO
        GEO --> REP
    end

    STEP --> COMPONENTS

    subgraph REPRESENTATIONS["Representations"]
        direction LR
        G3D["3D Gaussian"]
        G2D["2D Gaussian / Surfel"]
        QUAD["Quadric"]
        VOX["Sparse Voxel"]
        TRI["Triangle"]
        MESH["Mesh"]
        FIELD["Field"]
        ATTR["Attached Attributes<br/>Normal / Feature / Confidence / etc."]
    end

    REP --> REPRESENTATIONS
    G3D -.->|"derive / bind / constrain"| MESH
    G3D -.->|"derive"| FIELD
    G2D -.->|"convert / reconstruct"| MESH
    VOX -.->|"extract"| MESH
    TRI -.->|"connect / convert"| MESH
    ATTR -.-> G3D
    ATTR -.-> G2D
    ATTR -.-> QUAD
    ATTR -.-> VOX
    ATTR -.-> TRI
    ATTR -.-> MESH

    subgraph INPUTS["Observations / Priors"]
        IMG["Images"]
        CAM["Cameras"]
        DEPTHGT["Depth"]
        NORMALGT["Normals"]
        POINTS["Points / SfM / MVS"]
        OTHERGT["Other Geometry Priors"]
    end

    INPUTS --> STEP
    INPUTS --> OBJ

    subgraph OUTPUTS["Semantic Quantities"]
        RGB["RGB"]
        DEPTH["Depth<br/>with explicit definition"]
        NORMAL["Normal<br/>with explicit definition"]
        POS["Position / Geometry"]
        ALPHA["Alpha / Visibility"]
        FEATURE["Features"]
        AUX["Method-specific Quantities"]
    end

    QUANTITY --> OUTPUTS

    subgraph GEOMETRY["Geometry Operations"]
        MAPGEO["Map-based Geometry<br/>Depth / Normal Fusion"]
        DIRECTGEO["Representation-based Geometry<br/>Field / Marching / Direct Extraction"]
        PROCESS["Geometry Processing / Refinement"]
        MAPGEO --> PROCESS
        DIRECTGEO --> PROCESS
    end

    GEO --> GEOMETRY

    subgraph RECIPES["Method Recipes"]
        direction LR
        VANILLA["Vanilla 3DGS"]
        PGSR["PGSR"]
        RADE["RaDe-GS"]
        GOF["GOF"]
        SUGAR["SuGaR"]
        MILO["MILo"]
        OTHER["Other Methods"]
    end

    RECIPES --> METHOD
    RECIPES -.->|"select / replace / combine"| COMPONENTS

    STAGE -->|"finished"| EXPORT["Export"]
    REP --> EXPORT
    QUANTITY --> EXPORT
    GEO --> EXPORT
    EXPORT --> RESULT["Images / Maps<br/>Scene Representation<br/>Point Cloud / Mesh / Surface"]
```

</details>

### Method recipes

An experiment configuration supplies the inputs, selected method, and
settings for a specific run. A method recipe defines the scene
representations, the stages, and the rendering, objective, optimization, and
geometry components used in each stage. Recipes can share components or
select different components for the same role.

### Stage execution

A stage can run an optimization loop or perform a single operation such as a
geometry conversion. Periodic or conditional events can update the scene,
change what happens on later iterations, or trigger a stage transition.
A pipeline can optimize a scene representation, extract geometry from it,
and then refine that geometry in a later stage.

### Scene representations

A scene can contain several representations at once. A representation can
own its parameters or be computed from another representation. A recipe can
express relationships such as a field derived from a set of primitives or
primitives bound to a mesh. Stages pass updated scene state and computed
outputs such as depth maps, fields, and meshes to later stages.

### Geometric semantics

Rendering produces images and geometric quantities from the scene and
observation conditions. An objective can use rendered quantities, the
representation itself, and external priors. Optimization updates parameter
values, while representation updates can change the set of primitives or
their connectivity. Components can be combined when their input and output
definitions agree, including the coordinate convention, aggregation rule,
and valid regions for a depth map.

### Geometry processing and export

Geometry can be reconstructed by fusing image-space quantities such as
depth and normals, or extracted directly from a representation or a
derived field. The resulting geometry can feed another stage or be exported
alongside images, maps, and scene representations.

## Current state of the framework

**I've independently implemented more than a dozen Gaussian Splatting methods
in SplatForge, including custom CUDA kernels.** Studio currently offers 16
recipes through a common command line for training, checkpoints, evaluation,
and export. All 16 recipes support NVIDIA GPUs.

| Workflow | Methods |
| --- | --- |
| Surface reconstruction | 2DGS, QGS, PGSR, Unbiased Surfel, RaDe-GS, AmbiSuR, AmbiSuR TNT, GOF, SOF, GGGS, VCR-GauS, MILo, GSDF |
| Depth and mesh refinement | PAGaS, SuGaR |
| Gaussian editing | SoftGS |

I've written CUDA kernels for rasterization and ray compositing in 2DGS,
QGS, SOF, GGGS, AmbiSuR, GOF, MILo, and VCR-GauS. CUDA also handles ray
geometry in RaDe-GS, pixel-aligned splatting in PAGaS, Gaussian placement on
meshes in SuGaR, SDF grid interpolation and gradients in GSDF, and deformation
in SoftGS.
[CUDA sources](src/splatforge/providers/torch/gaussian/) · [Studio kernels](src/splatforge/studio/native_kernels.cu)

Unbiased Surfel uses a bundled CUDA extension with gsplat-derived
rasterization. PGSR renders through gsplat, and AmbiSuR TNT uses a Triton
renderer.

I tested the Studio methods across a mix of scenes and individual objects.
In direct comparisons, reconstruction results were close to those from the
official implementations. All 12 methods with comparable reference scores
met our quality target.
[Studio guide](docs/studio/PUBLIC_GUIDE.md) · [v0.1.2 release notes](docs/releases/0.1.2.md)

## Explore the code

| Source | Start here |
| --- | --- |
| [Gaussian operators](src/splatforge/gaussian/) | Versioned entry points and [tensor contracts](src/splatforge/gaussian/semantics.json) |
| [Torch providers](src/splatforge/providers/torch/gaussian/) | Covariance, ray geometry, SH, compositing, depth distortion, ambiguity, opacity fields, and patch ZNCC |
| [Method recipes](src/splatforge/studio/methods/) | Studio presets and training backends |
| [Studio](src/splatforge/studio/) | Data, representations, training, resume, evaluation, viewer, and exporters |
| [Core runtime](src/splatforge/core/) | Contracts, registries, provider capabilities, dispatch, and execution policy |
| [Mesh utilities](src/splatforge/mesh/) | Tetrahedral extraction and geometry I/O |
| [CUDA companion](commercial_unbiased_gsplat/) | Standalone operator package and Unbiased Surfel CUDA sources |
| [PGSR and Unbiased Surfel setup](docs/releases/pgsr-preview.md) | COLMAP input, CUDA dependencies and TSDF mesh export |
| [Tests](tests/) | Operator behavior, gradients, component integration, and synthetic workflows |

RaDe-GS can use a pinned gsplat port. For requirements by recipe, see the
[Studio guide](docs/studio/PUBLIC_GUIDE.md) and
[dependency notes](THIRD_PARTY.md).

## Try an operator

```python
import torch
from splatforge.gaussian import SurfaceOperators

ops = SurfaceOperators()
quaternions = torch.tensor([[1.0, 0.0, 0.0, 0.0]], requires_grad=True)
scales = torch.tensor([[0.1, 0.2, 0.3]], requires_grad=True)
covariance = ops("gaussian.covariance@1", quaternions, scales)
covariance.square().sum().backward()
```

Operator contracts are recorded in
[`semantics.json`](src/splatforge/gaussian/semantics.json).
The runtime rejects unsupported calls explicitly; backend substitutions are
not hidden behind the API.

## Run from source

Use Python 3.10 or later in a dedicated environment. Install a PyTorch build
appropriate for your machine, then clone and install the source:

```bash
git clone https://github.com/KCBtheone/SplatForge.git
cd SplatForge
python -m pip install -e '.[studio]'
splatforge methods
```

To exercise the shared workflow on a small CPU example:

```bash
splatforge demo --output demo-data --width 24 --points 48
sf-train gof --data demo-data --output outputs/demo --device cpu --backend torch \
  --steps 3 --set data.downscale=1 --set data.init_points=48 \
  --set model.opacity=0.7 --set densify.enabled=false \
  --set loss.geometric_start=0 --set train.export_on_finish=false
sf-export --run outputs/demo --device cpu \
  --set export.alpha_min=0.1 --set export.truncation=0.15
sf-viewer --run outputs/demo --device cpu
```

The demo uses an analytic sphere and generated images to exercise the workflow.
The commands use Bash line continuation; in PowerShell, put each command on
one line or use a backtick for continuation.

## Development status

The optional [CPU mesh processing layer](docs/mesh/PROCESSING.md) includes
clipping and capping, boundary patches, topology and intersection checks,
constrained smoothing, and quadric error simplification.

The prototype includes local tests and CPU CI for operators and synthetic
workflows. Paper benchmark parity, real-scene quality acceptance, and arbitrary
cross-method compatibility are not established by those checks. Accelerated
backends require their own numerical and performance validation.

## Documentation and development

- [Studio guide](docs/studio/PUBLIC_GUIDE.md): inputs, backends, plugins, and exports.
- [Studio architecture](docs/adr/0004-modular-surface-studio.md).
- [Roadmap](docs/ROADMAP.md): feasibility work, the first operator library, and later expansion.
- [Source and dependency notes](THIRD_PARTY.md).
- [v0.1.2 release notes](docs/releases/0.1.2.md).
- [v0.1.1 release notes](docs/releases/0.1.1.md).
- [Preparing a public preview](docs/releases/README.md).
- [Contributing](CONTRIBUTING.md).

For the source checks:

```bash
python -m pip install -e '.[studio,test]'
python tools/quality/run_phase0_checks.py
```

## License

In v0.1.1, SplatForge's original code and documentation use
[PolyForm Noncommercial License 1.0.0](LICENSES/PolyForm-Noncommercial-1.0.0.txt).
For commercial licensing, contact [KCBtheone](https://github.com/KCBtheone).

The gsplat-derived rasterization code in Studio and the standalone CUDA
companion retains its [Apache-2.0 license](LICENSES/Apache-2.0.txt).
See [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY.md](THIRD_PARTY.md)
for the license scope and attribution. The v0.0.1a3 release was distributed
under Apache-2.0.
