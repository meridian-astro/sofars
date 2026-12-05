# sofars (Python Bindings)

High-performance Python bindings for [`sofars`](https://github.com/meridian-astro/sofars) — a pure-Rust implementation of the IAU Standards of Fundamental Astronomy (SOFA) algorithms — built with PyO3, `rust-numpy`, and Rayon.

## Highlights

- **Full SOFA module coverage**: Exposes all 12 `sofars` submodules (`consts`, `ts`, `astro`, `cal`, `coords`, `eph`, `erst`, `fundargs`, `pnp`, `projection`, `star`, `vm`) with PEP 561 type stubs.
- **Bit-exact parity with Rust `sofars`**: Mixed Rust/Python pipelines get identical IEEE 754 `float64` results (0 ULP).
- **Multi-core batch acceleration**: `*_batch` functions accept 1D `float64` NumPy arrays (plus broadcastable Python `float` scalars), release the GIL, return vectorized 1D arrays or `(N, 3, 3)` / `(N, 2, 3)` tensors, and automatically engage Rayon multi-threading past calibrated thresholds.
- **Automatic star-independent hoisting**: Calls such as `atco13_batch`, `atci13_batch`, `atio13_batch`, `eceq06_batch`, `eqec06_batch`, `lteceq_batch`, `lteqec_batch`, `fk5hz_batch`, and `hfk5z_batch` compute epoch/site matrices once when epoch/site inputs are scalar.
- **Zero-copy fast paths**: C-contiguous 1D `float64` NumPy arrays are borrowed zero-copy; non-contiguous slices are handled automatically via temporary contiguous buffers.

## Installation

```bash
pip install sofars
```

For local development from the repository root:

```bash
maturin develop --manifest-path bindings/python/Cargo.toml --release
```

## Quick Start

### Scalar usage

```python
import sofars
from sofars import astro, consts, ts

utc1, utc2 = ts.dtf2d("UTC", 2013, 4, 2, 23, 15, 43.55)
tai1, tai2 = ts.utctai(utc1, utc2)
tt1, tt2 = ts.taitt(tai1, tai2)

astrom, eo = astro.apco13(
    utc1, utc2, 0.1550675,
    -0.0994, -0.2786, 625.0,
    50.995e-3 * consts.DAS2R, 376.723e-3 * consts.DAS2R,
    952.0, 18.5, 0.83, 0.55,
)
ri, di = astro.atciq(3.814, -0.218, 0.0, 0.0, 0.165, 0.0, astrom)
```

### Multi-core batch usage

```python
import numpy as np
from sofars import astro

n = 1_000_000
rc = np.linspace(0.0, 6.28, n, dtype=np.float64)
dc = np.linspace(-1.2, 1.2, n, dtype=np.float64)

# Mix 1D float64 arrays with scalar defaults for proper motion / parallax / rv
ri, di = astro.atciq_batch(rc, dc, 0.0, 0.0, 0.0, 0.0, astrom)
aob, zob, hob, dob, rob = astro.atioq_batch(ri, di, astrom)
```

For fallible batch functions (e.g. `ts.utctai_batch`, `astro.atco13_batch`), pass `on_error="nan"` to populate invalid rows with `NaN` instead of raising `sofars.StatusError`, or `parallel=False` to force single-threaded execution.

## Benchmarks (vs. `pyerfa`)

Measured on a Linux `x86_64` VM (`2` CPU cores, Python 3.12, `numpy 2.5.5`, `pyerfa 2.0.1.5`) using median wall time across warm-up and repeated runs. Speedups scale proportionally on hosts with more cores.

### Astrometry & Time Scales (`bench_vs_pyerfa.py`)

| N | Function | `pyerfa` | `sofars(seq)` | `sofars(par)` | Speedup (`par` vs `pyerfa` / `seq`) |
| ---: | :--- | ---: | ---: | ---: | :--- |
| 1,000 | `atco13 (fixed-epoch)` | 166.683 ms | 0.710 ms | 0.707 ms | **235.81x** / 1.00x |
| 1,000 | `atco13 (var-epoch)` | 168.302 ms | 162.960 ms | 87.552 ms | **1.92x** / 1.86x |
| 10,000 | `atciq` | 2.762 ms | 2.315 ms | 1.368 ms | **2.02x** / 1.69x |
| 10,000 | `atioq` | 3.062 ms | 3.062 ms | 1.932 ms | **1.58x** / 1.58x |
| 10,000 | `atco13 (fixed-epoch)` | 1649.688 ms | 5.488 ms | 3.117 ms | **529.28x** / 1.76x |
| 10,000 | `atco13 (var-epoch)` | 1690.398 ms | 1661.147 ms | 880.260 ms | **1.92x** / 1.89x |
| 10,000 | `utctai` | 1.510 ms | 1.348 ms | 0.733 ms | **2.06x** / 1.84x |
| 10,000 | `taitt` | 0.038 ms | 0.054 ms | 0.053 ms | 0.71x / 1.01x |
| 100,000 | `atciq` | 29.721 ms | 25.365 ms | 13.402 ms | **2.22x** / 1.89x |
| 100,000 | `atioq` | 34.248 ms | 34.074 ms | 17.988 ms | **1.90x** / 1.89x |
| 100,000 | `utctai` | 15.970 ms | 14.667 ms | 7.947 ms | **2.01x** / 1.85x |
| 100,000 | `taitt` | 1.579 ms | 1.537 ms | 1.137 ms | **1.39x** / 1.35x |
| 1,000,000 | `atciq` | 297.094 ms | 246.505 ms | 128.799 ms | **2.31x** / 1.91x |
| 1,000,000 | `atioq` | 319.347 ms | 331.158 ms | 172.008 ms | **1.86x** / 1.93x |
| 1,000,000 | `utctai` | 165.798 ms | 161.432 ms | 83.147 ms | **1.99x** / 1.94x |
| 1,000,000 | `taitt` | 14.338 ms | 17.164 ms | 10.558 ms | **1.36x** / 1.63x |
| 10,000,000 | `atciq` | 3123.919 ms | 2516.112 ms | 1348.523 ms | **2.32x** / 1.87x |
| 10,000,000 | `atioq` | 3936.687 ms | 3331.181 ms | 1763.084 ms | **2.23x** / 1.89x |
| 10,000,000 | `utctai` | 1493.739 ms | 1462.626 ms | 765.853 ms | **1.95x** / 1.91x |
| 10,000,000 | `taitt` | 87.057 ms | 173.657 ms | 114.891 ms | 0.76x / **1.51x** |

### Precession/Nutation, Ephemerides, Coordinates, Star Catalogs & Projection (`bench_phase2_vs_pyerfa.py`)

| N | Function | `pyerfa` | `sofars(seq)` | `sofars(par)` | Speedup (`par` vs `pyerfa` / `seq`) |
| ---: | :--- | ---: | ---: | ---: | :--- |
| 1,000 | `c2t06a` | 102.381 ms | 95.186 ms | 48.787 ms | **2.10x** / 1.95x |
| 1,000 | `nut06a` | 97.627 ms | 89.989 ms | 51.996 ms | **1.88x** / 1.73x |
| 1,000 | `epv00` | 73.552 ms | 75.843 ms | 38.622 ms | **1.90x** / 1.96x |
| 1,000 | `eqec06 (fixed-epoch)` | 0.332 ms | 0.139 ms | 0.135 ms | **2.47x** / 1.04x |
| 1,000 | `fk52h` | 0.515 ms | 0.456 ms | 0.412 ms | **1.25x** / 1.11x |
| 1,000 | `tpxes` | 0.065 ms | 0.058 ms | 0.058 ms | **1.12x** / 0.99x |
| 10,000 | `c2t06a` | 1033.246 ms | 951.049 ms | 476.389 ms | **2.17x** / 2.00x |
| 10,000 | `nut06a` | 980.369 ms | 909.647 ms | 460.638 ms | **2.13x** / 1.97x |
| 10,000 | `epv00` | 744.898 ms | 757.768 ms | 426.293 ms | **1.75x** / 1.78x |
| 10,000 | `eqec06 (fixed-epoch)` | 3.448 ms | 1.476 ms | 0.836 ms | **4.12x** / 1.76x |
| 10,000 | `eqec06 (var-epoch)` | 3.437 ms | 2.747 ms | 1.504 ms | **2.29x** / 1.83x |
| 10,000 | `fk52h` | 4.957 ms | 4.479 ms | 2.402 ms | **2.06x** / 1.86x |
| 10,000 | `tpxes` | 0.605 ms | 0.616 ms | 0.317 ms | **1.91x** / 1.94x |
| 100,000 | `c2t06a` | — | 9595.820 ms | 4778.226 ms | — / **2.01x** |
| 100,000 | `nut06a` | — | 9090.542 ms | 4608.376 ms | — / **1.97x** |
| 100,000 | `epv00` | — | 7717.138 ms | 3899.876 ms | — / **1.98x** |
| 100,000 | `eqec06 (fixed-epoch)` | 34.975 ms | 14.906 ms | 7.816 ms | **4.48x** / 1.91x |
| 100,000 | `eqec06 (var-epoch)` | — | 27.846 ms | 14.790 ms | — / **1.88x** |
| 100,000 | `fk52h` | 51.519 ms | 45.689 ms | 24.044 ms | **2.14x** / 1.90x |
| 100,000 | `tpxes`<sup>*</sup> | 7.113 ms | 7.191 ms | 4.398 ms | **1.62x** / 1.64x |

<sup>*</sup> `tpxes` at `N = 100,000` shows median across 15 repeated timed runs; heavy `pyerfa` runs above `N = 10,000` (`atco13`, `c2t06a`, `nut06a`, `epv00`, `eqec06 var-epoch`) are omitted (`—`).

- **Hoisting gains**: Fixed-epoch/site broadcasting reduces `O(N)` ephemeris and matrix evaluation to `O(1)`, delivering **235.81x–529.28x** on `atco13` and **4.12x–4.48x** on `eqec06` over `pyerfa`.
- **Multi-core & threshold tuning**: Compute-bound kernels (`atciq`, `atioq`, `utctai`, `c2t06a`, `nut06a`, `epv00`, `fk52h`) achieve ~**1.8x–2.3x** speedup on 2 cores, while `ParallelHint::Light` (`65,536` threshold) prevents thread wake-up overhead on trivial arithmetic (`taitt` at 10M is memory-bandwidth bound vs. C ufunc).

Reproduce locally from the repository root:

```bash
python bindings/python/benches/bench_vs_pyerfa.py
python bindings/python/benches/bench_phase2_vs_pyerfa.py
```

## Concurrency & `multiprocessing` Note

On Linux, Python's `multiprocessing` defaults to `"fork"` in older versions. Calling `os.fork()` **after** Rayon initializes its global thread pool in the parent process can deadlock child processes. When combining `sofars` batch calls with Python `multiprocessing`, either use `"spawn"` / `"forkserver"` start methods (`multiprocessing.get_context("spawn")`) or pass `parallel=False` inside forked workers.

## License & SOFA Terms of Use

This package is distributed under the **MIT License** (see `LICENSE`).

**Important SOFA Notice**: This software uses routines and computations derived from software provided by the International Astronomical Union's **Standards of Fundamental Astronomy (SOFA)** Board under the SOFA Software License, and does not itself constitute software provided by and/or endorsed by SOFA. Any published work or commercial product that includes results obtained using `sofars` must acknowledge the use of algorithms provided by the IAU SOFA Board.
