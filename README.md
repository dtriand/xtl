# XTL: A Crystallographic Tools Library

XTL is a collection of library code for everyday tasks in the workflow of the macromolecular crystallographer.

## Features
### API
- [`xtl.diffraction`](https://github.com/dtriand/xtl/tree/master/src/xtl/diffraction) : Interacting with diffraction images
  - [`Image`](https://github.com/dtriand/xtl/blob/master/src/xtl/diffraction/images/images.py) : Main interface for diffraction images
  - [`ImageMask`](https://github.com/dtriand/xtl/blob/master/src/xtl/diffraction/images/images.py) : Image masks
  - [`AzimuthalIntegrator1D/2D`](https://github.com/dtriand/xtl/blob/master/src/xtl/diffraction/images/integrators.py) : 1D and 2D azimuthal integration
  - [`AzimuthalCrossCorrelatorQQ_1`](https://github.com/dtriand/xtl/blob/master/src/xtl/diffraction/images/correlators.py) : Azimuthal cross-correlation
- [`xtl.pdbapi`](https://github.com/dtriand/xtl/tree/master/src/xtl/pdbapi) : REST API for RCSB PDB
  - [`Client`](https://github.com/dtriand/xtl/tree/master/src/xtl/pdbapi/client.py) : Client for search or data queries to RCSB PDB
- [`xtl.files`](https://github.com/dtriand/xtl/tree/master/src/xtl/files) : Custom file formats
  - [`NpxFile`](https://github.com/dtriand/xtl/tree/master/src/xtl/files/npx.py) : NPX file format (storing Numpy arrays w/ metadata)
- [`xtl_core`](https://github.com/dtriand/xtl/tree/master/packages/xtl-core) : Foundations, also on their own as `xtl-core` ([docs](https://dtriand.github.io/xtl/core/index.html))
  - [`Options`](https://dtriand.github.io/xtl/core/options.html) : API around [`pydantic.BaseModel`](https://docs.pydantic.dev/latest/concepts/models/)
  - [`Table`](https://dtriand.github.io/xtl/core/tables.html) : Structured tabular data

### CLIs
- [`xtl.autoproc`](https://dtriand.github.io/xtl/cli/xtl.autoproc.html) : Run multiple [autoPROC](https://www.globalphasing.com/autoproc/) jobs in parallel
- `xtl.diffraction` : Plot diffraction images, perform azimuthal integrations and cross-correlations
- `xtl.math spacing` : Convert between various definitions of scattering angle (2θ, d, q, etc.)

## Requirements
- Python 3.10 or newer (3.11 or newer recommended)

## Installation
XTL can be installed using:
```shell
pip install "xtl[all]"
```

Smaller installations are possible too:

| Command | What you get |
|---|---|
| `pip install xtl` | Units, `xtl.math`, crystallization, job execution and SAXS jobs |
| `pip install "xtl[extra]"` | Also `xtl.autoproc`, `pdbapi`, mmCIF files, scattering profiles, spectroscopy, tables and plots |
| `pip install "xtl[all]"` | Also diffraction images: `xtl.diffraction`, `diffplot`, `difftegrate`, `h5peek` |

XTL can also be installed directly from GitHub:
```shell
git clone https://github.com/dtriand/xtl .
pip install "./packages/xtl-core" ".[all]"
```

## Documentation
An, admittedly incomplete, API and CLI documentation is available at
[dtriand.github.io/xtl](https://dtriand.github.io/xtl/index.html).

## Contribute

- Source code: [github.com/dtriand/xtl](https://github.com/dtriand/xtl)
- Issue tracker: [github.com/dtriand/xtl/issues](https://github.com/dtriand/xtl/issues)

To set up a copy of the repository for development with [uv](https://docs.astral.sh/uv/), run
`uv sync --all-packages --all-extras --all-groups` and activate the environment in `.venv`. `just` then lists the
commands for everyday tasks, *e.g.*:

| Command | What it does |
|---|---|
| `just test tests/cli` | Run the tests, or only some of them |
| `just test-fast` | Run almost all tests, in parallel |
| `just lint` | Check and format all files |
| `just types` | Check the types of `xtl-core` |
| `just docs` | Build the documentation |
| `just check` | All of the above, before a push |

## License
XTL is licensed under GNU GPLv3 or later.
