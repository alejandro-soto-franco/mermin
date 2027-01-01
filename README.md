# mermin

![Rust · Microscopy](https://img.shields.io/badge/Rust-Microscopy-26675f?style=flat-square)

Mermin measures how neighbouring cells align in fluorescence images. It reports cell shapes, orientation correlations and defects in the orientation field. Supply the nuclear and fibre channels yourself or let the reader infer them from image metadata.

The name honours [N. David Mermin](https://en.wikipedia.org/wiki/N._David_Mermin) and his work on topological defects in ordered media.

[Install](#install) · [Features](#features)

<img src="docs/readme/example.png" alt="Director fields around two separate defects with charges plus one half and minus one half." width="610">

Analytic director fields with angle $\theta=q\varphi$ modulo $\pi$. The dashes mark a circuit around each core. The rods have no preferred end. [Figure source](docs/readme/example.tex)

<details>
<summary>Packages, documentation and build status</summary>

[![CI](https://github.com/alejandro-soto-franco/mermin/actions/workflows/ci.yml/badge.svg)](https://github.com/alejandro-soto-franco/mermin/actions/workflows/ci.yml)
[![Python](https://github.com/alejandro-soto-franco/mermin/actions/workflows/python.yml/badge.svg)](https://github.com/alejandro-soto-franco/mermin/actions/workflows/python.yml)
[![Crates.io](https://img.shields.io/crates/v/mermin.svg)](https://crates.io/crates/mermin)
[![PyPI](https://img.shields.io/pypi/v/mermin.svg)](https://pypi.org/project/mermin/)
[![docs.rs](https://docs.rs/mermin/badge.svg)](https://docs.rs/mermin)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![MSRV](https://img.shields.io/badge/MSRV-1.85-blue.svg)](Cargo.toml)

</details>

## Features

- Minkowski tensor shape analysis: $W_0$ (area), $W_1$ (perimeter), $W_1^{1,1}$ (elongation tensor), $W_1^{s,0}$ ($k$-atic shape modes for $k = 1, 2, 4, 6$)
- Fourier boundary decomposition: a second shape descriptor to compare with Minkowski tensors
- Multiscale structure tensor: orientation $\theta(\mathbf{x})$ and coherence $C(\mathbf{x})$ fields at logarithmically spaced scales (subcellular to tissue scale)
- $k$-atic order parameter fields: $\psi_k(\mathbf{x}, \sigma) = C \cdot e^{ik\theta}$ for arbitrary $k$
- Nuclear ellipse fitting: aspect ratio and orientation from DAPI masks via moments of inertia
- Topological defect detection: plaquette winding of a sampled angle field or native SO(3) holonomy. Winding infers charge from the oriented circulation. The holonomy route used by `analyze()` assigns a magnitude of $1/k$ per detection. See the topology comparison below.
- Persistent homology: boundary matrix reduction on a Delaunay filtration by ascending alignment magnitude. `mermin-topo` implements it and Python exposes it; `analyze()` does not call it yet and `AnalysisResult.persistence` is always empty
- Orientational correlation functions: $G_k(r) = \langle \cos k(\theta_i - \theta_j) \rangle$ with exponential fit for correlation length $\xi_k$
- Ripley's $K$-function: spatial clustering analysis for defect point patterns
- Spatial block bootstrap: confidence intervals under spatial autocorrelation
- Permutation tests: condition comparison against a relabelling null distribution
- Frank elastic energy: splay $(\nabla \cdot \hat{\mathbf{n}})^2$ and bend $|\hat{\mathbf{n}} \times \nabla \times \hat{\mathbf{n}}|^2$ decomposition from the director field
- Landau–de Gennes parameter fitting: extract $(a, b, c, K)$ from experimental $\mathbf{Q}$-tensor fields
- Activity estimation: $\zeta_{\text{eff}}$ from defect density via mean-field active nematic theory
- Volterra-compatible output: fitted parameters exported as JSON for forward simulation with [volterra](https://crates.io/crates/volterra-nematic)

## Install

### Python

```bash
pip install mermin
```

Segmentation runs on a deterministic threshold and watershed backend by default,
with no extra dependency. Cellpose 4 is optional:

    uv add "mermin[cellpose]"

It installs torch and torchvision and downloads a model checkpoint on first use.
With the extra installed, `mermin.analyze` selects Cellpose. Without it the threshold
backend runs and a warning names the fallback. Pass `segmentation="threshold"`
to select the threshold backend and silence the warning.

Requires Python 3.11+. [maturin](https://www.maturin.rs/) compiles the Rust extension automatically.

### Rust (for library use)

```toml
[dependencies]
mermin = "0.5"
```

### Build from source

```bash
git clone https://github.com/alejandro-soto-franco/mermin.git
cd mermin
pip install maturin
maturin develop --release
```

## Quick start

### Python

```python
import mermin

# Explicit role mapping and pixel size. `channels` maps roles, not names,
# to channel indices: "nuclear" and "fibre" are the only two roles.
result = mermin.analyze(
    "path/to/image.tif",
    channels={"nuclear": 0, "fibre": 1},
    pixel_size_um=0.69,
)

print(result.summary())
# mermin analysis: 847 cells, 12 defects, Frank ratio = 1.31
# The defect count is the number of windings detect_defects found in the
# director field, not a physical defect count; see Analysis Pipeline.

# Per-cell measurements as a polars DataFrame
result.cells.head()

# Metadata-driven: with neither `channels` nor `pixel_size_um` given, roles
# and pixel size are both read from the file's own metadata. An image with
# no calibration raises `mermin.ingest.PixelSizeError` naming the file.
result = mermin.analyze("path/to/image.tif")

# Batch analysis across conditions. `report()` writes each image's summary
# to a per-condition JSON file; it performs no statistical comparison.
experiment = mermin.Experiment(pixel_size_um=0.69)
experiment.add_condition("ctrl", ["d01.tif", "d02.tif", "d03.tif"])
experiment.add_condition("tgfb1", ["d07.tif", "d08.tif", "d09.tif"])
comparison = experiment.run()
comparison.report("output/")
```

## Breaking changes (0.5.0)

- `cellpose_diameter` is removed from `analyze()`. Backend parameters now
  live on the backend itself: `segmentation=mermin.backends.CellposeBackend(diameter=30.0)`.
- Cellpose is no longer a base dependency. It is the optional extra
  `mermin[cellpose]`, and must be version 4 or newer. Without it,
  segmentation runs on the threshold backend and a warning names the
  fallback.
- Python 3.10 is no longer supported. The minimum is 3.11, because
  `bioio-ome-zarr` requires it in every release mermin can build against.
- `analyze()` gains `segmentation` and `mask_cache` parameters, and
  `AnalysisResult` gains `segmentation`, recording which backend ran.

## Breaking changes (0.4.0)

- `channels` maps roles to channel indices, not channel names to indices.
  `channels={"dapi": 0, "vimentin": 1}` no longer resolves; pass
  `channels={"nuclear": 0, "fibre": 1}`, or omit `channels` entirely to
  resolve roles from file metadata.
- `pixel_size_um` no longer defaults, in `analyze`, `open_image` and
  `Experiment` alike. Pass it explicitly or rely on the file's own
  calibration; an image with neither raises `mermin.ingest.PixelSizeError`
  that names the file.
- `io.py`, `load_tiff` and `discover_tiffs` are removed without a
  compatibility shim. `mermin.ingest.open_image` replaces them: it resolves roles
  from metadata and reads TIFF, OME-TIFF and OME-Zarr via bioio.

### Rust

```rust
use mermin::shape::{minkowski_w0, minkowski_w1_tensor, elongation_from_w1_tensor};
use mermin::orient::{structure_tensor, katic_order_field};
use mermin::topo::detect_defects;
use mermin::{BoundaryContour, ImageField, Point2};

// Shape analysis on a cell boundary
let contour = BoundaryContour::new(points)?;
let area = minkowski_w0(&contour);
let tensor = minkowski_w1_tensor(&contour);
let (elongation, angle) = elongation_from_w1_tensor(&tensor);

// Orientation field from vimentin channel
let st = structure_tensor(&vimentin_field, 4.0);
let psi2 = katic_order_field(&st, 2);

// Defect detection
let defects = detect_defects(&cell_thetas, nx, ny, 2, std::f64::consts::FRAC_PI_2);
```

## Crate structure

- **mermin** · Facade crate, re-exports everything
- **mermin-core** · `CellRecord`, `ImageField`, `BoundaryContour`, `KValue`, error types
- **mermin-shape** · Minkowski tensors, Fourier decomposition, shape index, convexity
- **mermin-orient** · Multiscale structure tensor, $k$-atic order parameter fields, nuclear ellipse fitting
- **mermin-topo** · Defect detection (via [cartan-geo](https://crates.io/crates/cartan-geo) holonomy), Poincaré–Hopf validation, persistent homology
- **mermin-stats** · Orientational correlation $G_k(r)$, Ripley's $K$, spatial block bootstrap, permutation tests
- **mermin-theory** · Frank energy, Landau–de Gennes fitting, activity estimation, volterra-compatible JSON output
- **mermin-py** · PyO3 bindings exposing all crates to Python

## Analysis pipeline

```
TIFF, OME-TIFF, OME-Zarr (nuclear + fibre channels)
  |
  +-- 1. Preprocessing: percentile contrast normalisation
  |
  +-- 2. Segmentation: backend protocol (nuclei), watershed (cell bodies)
  |
  +-- 3. Shape analysis: Minkowski tensors, Fourier modes, morphometrics
  |
  +-- 4. Orientation: multiscale structure tensor, k-atic fields, nuclear ellipse
  |
  +-- 5. Topology: defect detection (holonomy)
  |
  +-- 6. Statistics: G_k(r), Ripley's K, block bootstrap, permutation tests
  |
  +-- 7. Theory: Frank energy, Landau–de Gennes fit, activity estimation
  |
  +-- Output: `AnalysisResult` (per-cell polars DataFrame, field arrays, in memory).
      `Experiment.report()` writes a JSON summary of per-image results.
```

`analyze()` returns per-cell shape, orientation, defect, correlation and theory measurements. Stage 5 applies the native holonomy detector at the middle structure-tensor scale. The topology comparison below gives results for analytic and image-derived fields.

Neighbour-graph construction (`build_neighbor_graph`), Poincaré–Hopf validation
and persistent homology are implemented but `analyze()` does not call them yet.
`AnalysisResult.persistence` is always empty. Of stage 6, `analyze()` calls
only `orientational_correlation`. Ripley's $K$, block bootstrap and permutation
tests are implemented in `mermin-stats` and exposed to Python. Of stage 7,
`analyze()` calls only `frank_energy` and `estimate_ldg_params`. Activity
estimation is implemented in `mermin-theory` and exposed to Python. Plotting
and HTML report generation (`mermin.viz`) remain to be written.

## Topology on synthetic fields

The phantom tests supply the same analytic director field to both
detectors. Winding recovers each known core within the stated position
tolerance.

| Phantom | Truth | Winding | Holonomy |
|---|---|---|---|
| `uniform_director` | 0, $q = 0$ | 0, $q = 0$ | 0, $q = 0$ |
| `defect_pair` | 2, $q = 0$ | 2, $q = 0$, both cores within one pixel | 2, $q = +1.0$ |
| `radial_defect` | 1, $q = +1$ | 1, $q = +1$, core within one pixel | 2, $q = 0$ |
| `hexatic_lattice` ($k=6$) | 0, $q = 0$ | 0, $q = 0$ | 0, $q = 0$ |

The holonomy route takes each detection's sign from an off-diagonal entry of
the holonomy matrix and fixes the magnitude at $1/k$
(`mermin-topo/src/defects.rs`). It cannot report a $+1$ core as one
detection when $k=2$. A pair of half-charge cores assigned the same sign
sums to $\pm 1$.
The winding route reads both from the circulation of wrapped bond differences
around a plaquette, which is an integer multiple of $2\pi/k$ by construction.
It evaluates on the dual lattice, since a core sitting on a lattice node puts
several bond differences at exactly half the period, where the sense of the
turn is undefined. Prior comparisons with the primal-lattice `volterra.braid_detect_defects_winding`
returned one core for `defect_pair` and none for `radial_defect`. The
node-centred cores put bonds at the ambiguous half-period in those fixtures.

On image-derived fields, both routes depend on the recovered orientation.
An earlier run on the synthetic images gave the following measurements.
The `defect_pair` grating recovers at a median coherence of 0.998, and there
the winding route returns a net charge of 0.00 against the holonomy route's
+3.00. The `radial_defect` grating recovers at a median coherence of 0.053 at
the scale stage 5 uses, and 0.350 at $\sigma = 1$; at that coherence the
orientation field is largely noise and both routes report hundreds of
detections. These measurements motivate a separate check of scale selection on curved gratings.

## Angle Conventions

`nuclear_angle` and `elongation_angle` are measured from the opposite axis to
the second-moment convention. An ellipse whose pixel covariance gives a
major-axis angle $\theta = \tfrac{1}{2}\mathrm{atan2}(2C_{xy}, C_{xx}-C_{yy})$
with rows indexed downwards, appears in `nuclear_angle` as
$\pi/2 - \theta$ modulo $\pi$. Measured over 79 cells of a simulated tissue
whose director is known from the model's pixels, the median absolute
angular error is 0.34 degrees with the conversion and 22.9 degrees
without it.

`fields["theta"]` is the structure-tensor orientation and is a separate
quantity from either.

## Independent $k$-atic measurements

mermin's Rust crates compute three independent orientational measurements per cell, each with a distinct physical meaning. In 0.5.0 `analyze()` assembles none of the three into its per-cell `cells` table. `result.fields["theta"]` and `result.fields["coherence"]` contain the underlying orientation field and `result.correlations` contains the population-level $G_k(r)$. A caller can derive the measurements from these.

| Measurement | Source | What it captures |
|-------------|--------|-----------------|
| Shape $k$-atic | Minkowski tensors $W_1^{s,0}$ on cell boundary | How the cell is shaped (elongation, polygonality) |
| Internal $k$-atic | Structure tensor of vimentin within cell territory | How cytoskeletal fibres are organised inside |
| Collective $k$-atic | Neighbour correlations on Delaunay graph | How aligned the cell is with its neighbours |

Agreement or disagreement between these layers is diagnostic. A TGF-$\beta$-treated myofibroblast shows concordance across all three. A ROCK-inhibited cell may show a round shape (low shape $k{=}2$) but residual internal fibre alignment (higher internal $k{=}2$).

Shape $k$-atic modes are computed per cell in `mermin-shape`. Internal and collective $k$-atic values are computed by `mermin-orient` and `mermin-stats` respectively, and are exposed to Python.

## Performance

All numerics run in Rust under rayon. Measured against scikit-image, scipy, shapely, and numpy on a 16-thread AMD Ryzen CPU:

| Operation | mermin | Reference | Speedup |
|-----------|--------|-----------|---------|
| Structure tensor (1000x1000, sigma=4) | 31 ms | scikit-image 73 ms | 2.4x faster |
| Multiscale structure tensor (1000x1000, 6 scales) | 234 ms | scikit-image 823 ms | 3.5x faster |
| Structure tensor at microscopy scale (4015x4015) | 688 ms | scikit-image 1793 ms | 2.6x faster |
| Nuclear ellipse fitting (200 nuclei) | 0.7 ms | scikit-image regionprops 22 ms | 31x faster |
| Orientational correlation G_k(r) (1000 cells) | 4.8 ms | numpy 426 ms | 88x faster |
| Shape analysis (500 cells, full descriptors) | 51 ms | shapely (area+perim only) 13 ms | 4x slower, 10x more computed per cell |

The structure tensor pipeline (Scharr gradient, fused triple Gaussian blur, eigendecomposition) runs in parallel end to end under rayon and uses `unsafe` interior-pixel fast paths. Shape analysis computes Minkowski tensors, Fourier spectrum, convexity and k-atic modes for every cell in a single pass.

Precision: polygon area and perimeter match shapely to machine precision (rel err = 0). Frank energy splay/bend agreement with numpy at rel err < 1e-14.

## Dependencies

mermin uses the [cartan](https://crates.io/crates/cartan) ecosystem for differential geometry:
- cartan-geo: holonomy-based topological defect detection
- cartan-optim: Riemannian trust region for Landau–de Gennes fitting

Python dependencies: numpy, polars, scikit-image, scipy, tifffile, and [bioio](https://github.com/bioio-devs/bioio) (with the `bioio-ome-tiff`, `bioio-ome-zarr` and `bioio-tifffile` plugins) for file I/O. Cellpose 4 is an optional extra, `mermin[cellpose]`.

## License

MIT
## Discrete winding and ambiguity (0.6.0)

The independent Python winding route reads the oriented integer circulation
of each plaquette on a sampled k-atic angle field. The input is a field,
not an image; a recovered orientation at low coherence is not guaranteed
to represent the underlying director. On a complete periodic grid shared
oriented edges cancel exactly in the integer discretisation, so the total
winding is zero when every plaquette is resolved. The open-grid boundary
must be treated separately.

Use `mermin.detect_defects_winding(theta, k=2, periodic=True)` for periodic
dual-lattice coordinates, including seam cells. Merging groups only like-sign cores. Bonds exactly at a half-period, and vanishing dual averages, are
ambiguous and rejected rather than silently counted as zero. For direct
angle fields, `mermin.diagnose_winding` returns an integer field and explicit
active/ambiguous masks; zero entries on ambiguous cells are placeholders.
The native holonomy detector is a different estimator; neither detector is
a universal image-based defect ground-truth procedure.

The native topology crate also exposes checked density estimation for arbitrary
symmetry order k. Its phase lift has degree n and physical charge n/k (the
nematic normalisation must be scaled by 2/k for a general k-atic field).
The separate shared-edge polygon-integral routine implements discrete
Stokes: interior bond integrals cancel algebraically and the open-grid
total equals the exterior contour, while the torus total vanishes.
These are finite-region geometric integrals; a nonconstant boundary magnitude
does not in general yield an integer winding or a quantised charge.

This branch's analytic phantom tests recover the stated counts, charges and
core positions to the declared tolerance. Independent odd-period lattice
controls exercise torus closure, gauge shifts, periodic translation, ambiguity
and seam merging. These are controlled numerical tests, not a claim of
microscopy dataset validation.
