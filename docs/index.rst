zfpBind
=======

zfpBind provides Python bindings for `zfp <https://github.com/LLNL/zfp>`_, LLNL's compressed format for floating-point and integer arrays. zfp's C/C++ code does all the compression, and zfpBind translates between NumPy and zfp.

With zfpBind you can:

* **Compress NumPy arrays in any zfp mode.** Choose fixed-rate, fixed-precision, fixed-accuracy, reversible (lossless) or expert mode.
* **Read and write standard zfp streams.** The ``zfp`` command line tool and LLNL's zfpy read zfpBind's streams, and zfpBind reads theirs.
* **Random access compressed data.** :class:`~zfpbind.array.ZfpArray` keeps an array compressed in memory and reads or writes any part of it with NumPy indexing. It saves to bytes, so you can store it in a file or dataset and load it back.

zfpBind has the same limitations as zfp. See :doc:`modes` and :doc:`random_access` for more details.

zfpBind builds zfp from its develop branch at commit `f55520c <https://github.com/LLNL/zfp/commit/f55520c407ce7eb9772aeba61db78b0b9e192fae>`__ (December 2026). We'd rather build zfpBind from an official release, but the last zfp release, 1.0.1, is from December 2023, and develop has since fixed bugs that affect zfpBind.

zfpBind vs zfpy
---------------

zfpy is LLNL's Python bindings for zfp. Both packages run the same zfp code and read each other's streams. Compared with zfpy, zfpBind adds:

* Random access to compressed arrays. zfpy compresses and decompresses whole arrays only.
* Faster compression on multicore machines, because zfpBind compresses on several threads in every mode. Fixed-rate streams also decompress faster.
* Wheels for Python 3.10, which zfpy doesn't publish.

:doc:`zfpy` has the full comparison.

.. toctree::
   :hidden:
   :caption: Getting started

   installation
   quickstart

.. toctree::
   :hidden:
   :caption: User guide

   modes
   random_access
   zfpy

.. toctree::
   :hidden:
   :caption: Examples

   examples/basic_usage
   examples/zfpy_benchmark

.. toctree::
   :hidden:
   :caption: Reference

   api/index
