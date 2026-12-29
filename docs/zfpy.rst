zfpBind vs zfpy
===============

`zfpy <https://zfp.readthedocs.io/en/latest/python.html>`_ is LLNL's Python package for zfp. Both packages compress NumPy arrays with the same zfp code and write the same stream format, so each package reads the other's streams. This page compares zfpBind with zfpy 1.0.1, the current release at the time of writing.

Features
--------

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - Feature
     - zfpBind
     - zfpy 1.0.1
   * - Compression modes
     - All five, including expert mode
     - All but expert mode, which it can only read
   * - Random access
     - :class:`~zfpbind.array.ZfpArray`
     - No
   * - Multithreading
     - Compression in every mode, and decompression of fixed-rate streams
     - No
   * - Headerless streams
     - No
     - Yes
   * - Decompress into an existing array
     - No
     - Yes
   * - Input
     - Any array-like, either byte order
     - ``numpy.ndarray`` in native byte order
   * - Python versions with prebuilt wheels
     - 3.10 to 3.15
     - 3.11 to 3.15
   * - Bundled zfp
     - develop branch, commit `f55520c <https://github.com/LLNL/zfp/commit/f55520c407ce7eb9772aeba61db78b0b9e192fae>`__
     - 1.0.1

Speed
-----

On one thread zfpBind is at least as fast as zfpy, and typically faster. Most of its speed comes from threads, which it uses wherever zfp's format allows. It compresses on several threads in every mode, and it decompresses fixed-rate streams on several threads because every block has the same size and a known position. In the other modes a block's position depends on the blocks before it, so decompression stays on one thread and runs at about zfpy's speed.

By default zfpBind uses one thread per MiB of data, up to the number of CPUs available. The output is the same for any number of threads. :doc:`examples/zfpy_benchmark` times both packages.

Error Handling
--------------

zfpBind checks its input more strictly than zfpy 1.0.1:

* zfpy treats a negative setting as unset and falls back to lossless compression, so ``compress_numpy(a, rate=-1)`` succeeds. zfpBind raises ``ValueError``.
* zfpy compresses broadcast views, such as ``np.broadcast_to(row, shape)``, as the wrong values. zfpBind copies them first and compresses them correctly.
* zfp doesn't check where its input buffer ends. zfpBind pads a truncated or corrupt stream before decoding it, so you get an error or wrong values instead of a read past the end of the buffer.

Bundled zfp
-----------

zfpy 1.0.1 includes the zfp 1.0.1 release from December 2023. zfpBind builds zfp from its develop branch at commit `f55520c <https://github.com/LLNL/zfp/commit/f55520c407ce7eb9772aeba61db78b0b9e192fae>`__ (December 2026), which fixes these bugs in 1.0.1:

* An overflow in ``zfp_stream_maximum_size()`` made the output buffer too small for streams over about 512 MB.
* The decoder had undefined behavior.
* 1-D arrays with 2\ :sup:`32` or more elements didn't work.

The stream format hasn't changed, so the two packages still read each other's streams.

Using Both
----------

Streams move freely between the two packages:

.. code-block:: python

   import zfpy
   import zfpbind

   blob = zfpbind.compress(data, tolerance=1e-3)
   zfpy.decompress_numpy(blob)        # zfpy reads zfpBind streams

   blob = zfpy.compress_numpy(data, rate=8)
   zfpbind.decompress(blob)           # zfpBind reads zfpy streams

zfpBind's test suite checks both directions. zfpy has no wheels for Python 3.10, so those tests are skipped there.
