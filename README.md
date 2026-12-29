# zfpBind

![Python versions tested](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14%20%7C%203.15-blue) 
[![DOI](https://zenodo.org/badge/github/1479665759.svg)](https://doi.org/10.5281/zenodo.25737560)

zfpBind provides Python bindings for [zfp](https://github.com/LLNL/zfp), LLNL's compressed format for floating-point and integer arrays. All compression is done by zfp's C/C++ code.

With zfpBind you can:

- **Compress NumPy arrays in any zfp mode.** Choose fixed-rate, fixed-precision, fixed-accuracy, reversible (lossless) or expert mode.
- **Read and write standard zfp streams.** Output is interchangeable with the `zfp` command line tool and LLNL's `zfpy`.
- **Access compressed data randomly.** zfp's compressed arrays support NumPy-style reads and writes and decompress only the blocks an index needs.
- **Serialize compressed arrays.** Save a compressed array as bytes (e.g. in HDF5) and load it back for random access.


## zfpBind vs zfpy

LLNL's own Python bindings, [zfpy](https://zfp.readthedocs.io/en/latest/python.html), cover zfp's stream API. Both packages read and write the same stream format, so streams move freely between them. zfpBind adds:

- **Speed.** Compression runs on several threads in every mode, and so does decompression of fixed-rate streams, with output identical to single-threaded zfp. Large arrays compress several times faster than with zfpy, fixed-rate streams also decompress several times faster, and other decompression runs at about zfpy's speed. 
- **Random access.** `ZfpArray` wraps zfp's C++ compressed arrays, with NumPy-style reads and writes and serialization to bytes. zfpy compresses whole arrays only.
- **Expert mode.** `compress` takes `minbits`, `maxbits`, `maxprec` and `minexp`. zfpy can't write expert-mode streams.
- **Stricter input checks.** zfpBind requires exactly one compression mode, accepts non-native byte order, and compresses broadcast views correctly (zfpy 1.0.1 compresses the wrong values).
- **A newer zfp.** zfpBind builds zfp's develop branch, which fixes a buffer overflow for streams larger than about 512 MB.
- **Python 3.10.** zfpBind publishes wheels for Python 3.10 to 3.15. zfpy's start at 3.11.

zfpy can write headerless streams and decompress into an existing array, which zfpBind can't. See [zfpBind vs zfpy](https://byron-selvage.github.io/zfpBind/zfpy.html) for the full comparison.


## Example

```python
import numpy as np
import zfpbind

data = np.random.default_rng(0).normal(size=(500, 800)).cumsum(axis=1)

# Whole-array compression in any mode
blob = zfpbind.compress(data, tolerance=1e-3)
restored = zfpbind.decompress(blob)

# Random access (fixed-rate)
za = zfpbind.ZfpArray(data, rate=12)
window = za[100:200, 300:400]  # decompresses only the blocks it needs
za[0, :] = 0.0                 # writes through zfp's cache
za2 = zfpbind.ZfpArray.frombytes(za.tobytes())
```

## Installation

zfpBind requires Python 3.10 or newer.

```bash
pip install zfpbind
```

zfp is compiled into the package, so you don't need to install it separately.

Building from source needs a C/C++ compiler. zfp is a git submodule, so clone with `--recursive`:

```bash
git clone --recursive https://github.com/Byron-Selvage/zfpBind.git
cd zfpBind
pip install -e ".[dev]"
```

## Documentation

Full documentation is available at [byron-selvage.github.io/zfpBind](https://byron-selvage.github.io/zfpBind/), including:

- [Quick start](https://byron-selvage.github.io/zfpBind/quickstart.html)
- [Compression modes](https://byron-selvage.github.io/zfpBind/modes.html)
- [Random access](https://byron-selvage.github.io/zfpBind/random_access.html)
- [zfpBind vs zfpy](https://byron-selvage.github.io/zfpBind/zfpy.html)
- [Examples](https://byron-selvage.github.io/zfpBind/examples/basic_usage.html)
- [API reference](https://byron-selvage.github.io/zfpBind/api/index.html)

## Citation
Byron Selvage. (2026). Byron-Selvage/zfpBind: v0.1.1 (Version v0.1.1) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25737563

## License

zfpBind is licensed under the [GNU Lesser General Public License](LICENSE). It includes [zfp](https://github.com/LLNL/zfp) (in `extern/zfp`), which is distributed under its own [BSD license](extern/zfp/LICENSE).
