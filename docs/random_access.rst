Random Access
=============

:class:`~zfpbind.array.ZfpArray` keeps an array compressed in memory and lets you read and write parts of it with NumPy indexing. It wraps zfp's C++ `compressed arrays <https://zfp.readthedocs.io/en/latest/arrays.html>`__, which store every block at the same size. zfp can then find any block without decompressing the others, which is why compressed arrays only support fixed-rate mode.

Using ZfpArray
--------------

Create an array from your data and a rate in bits per value:

.. code-block:: python

   import numpy as np
   from zfpbind import ZfpArray

   data = np.random.default_rng(0).normal(size=(1000, 2000)).cumsum(axis=1)
   za = ZfpArray(data, rate=16)
   print(za.shape, za.dtype, za.compression_ratio)

Index it like a NumPy array. Reading returns a new NumPy array, and assignment writes into the compressed array, with NumPy's broadcasting:

.. code-block:: python

   row = za[10]
   window = za[100:200, 500:600]
   picked = za[[1, 5, 9], ::10]

   za[0, :] = 0.0
   za[10:20, 5] = np.arange(10)
   za[za[:, 0] > 0.5] = -1.0        # boolean mask of rows

   full = np.asarray(za)            # decompresses everything

zfp keeps recently used blocks decompressed in a cache, and writes change the cached copy. zfp compresses a changed block again when it leaves the cache, when you call :meth:`~zfpbind.array.ZfpArray.flush_cache`, or when you save the array. The default cache size depends on the array's shape. If your reads keep moving between more blocks than the cache holds, a larger cache helps:

.. code-block:: python

   za = ZfpArray(data, rate=16, cache_size=64 * 2**20)   # 64 MiB

Saving and Loading
------------------

:meth:`~zfpbind.array.ZfpArray.tobytes` saves the array in zfp's own format, and :meth:`~zfpbind.array.ZfpArray.frombytes` loads it back ready for random access. Pickle and :mod:`copy` work too.

.. code-block:: python

   blob = za.tobytes()
   za2 = ZfpArray.frombytes(blob)

Limitations
-----------

These limits come from zfp's compressed arrays:

* Only fixed-rate mode is supported. For the other modes, compress the whole array with :func:`zfpbind.compress`.
* Only ``float32`` and ``float64`` data are supported.
* zfp rounds the rate up so each block fills a whole number of 64-bit words, and :attr:`~zfpbind.array.ZfpArray.rate` reports the rounded value. A 2-D array, for example, uses a multiple of 4 bits per value.
* :meth:`~zfpbind.array.ZfpArray.tobytes` raises ``RuntimeError`` above 2048 bits per block, which is a rate of 512 (1-D), 128 (2-D), 32 (3-D) or 8 (4-D).
* Writing into a block compresses the whole block again, so its other values can shift slightly, within the error of the rate.
* Compressed arrays aren't thread-safe. If several threads share one, guard it with a lock.

One limit comes from zfpBind. An index is read through its bounding box, so ``za[[0, -1]]`` decompresses everything between the first and last element, and a large step such as ``za[::100]`` reads every block it spans. Writes with such an index need memory for the whole box, although only the selected elements change.
