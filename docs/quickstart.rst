Quick Start
===========

zfpBind compresses an array in one of two ways. A zfp stream holds the whole array and is decompressed in one go. A compressed array stays compressed in memory, and you can read and write parts of it.

Compress a Whole Array
----------------------

:func:`~zfpbind.stream.compress` turns a NumPy array into a zfp stream (``bytes``), and :func:`~zfpbind.stream.decompress` turns it back. A keyword argument picks the compression mode. Here ``tolerance`` sets the largest absolute error zfp may introduce:

.. code-block:: python

   import numpy as np
   import zfpbind

   data = np.random.default_rng(0).normal(size=(500, 800)).cumsum(axis=1)

   blob = zfpbind.compress(data, tolerance=1e-3)
   restored = zfpbind.decompress(blob)

   print(f"ratio: {data.nbytes / len(blob):.1f}x")
   print(f"max error: {np.abs(restored - data).max():.2e}")

The stream starts with a header that records the dtype, shape and compression settings. :func:`~zfpbind.stream.stream_info` reads it without decompressing anything:

.. code-block:: python

   info = zfpbind.stream_info(blob)
   print(info.dtype, info.shape, info.mode, info.params)

zfpy and the ``zfp`` command line tool can read these streams too. :doc:`modes` describes the other modes.

Random Access
-------------

:class:`~zfpbind.array.ZfpArray` keeps the data compressed in memory and decompresses only the blocks you index. It uses fixed-rate mode, so you give it a rate in bits per value:

.. code-block:: python

   from zfpbind import ZfpArray

   za = ZfpArray(data, rate=12)

   window = za[100:200, 300:400]       # a NumPy array
   za[0, :] = 0.0                      # writes into the compressed array
   full = np.asarray(za)               # decompresses everything

To keep a compressed array for later, save it as bytes. The bytes can go anywhere a byte string can, such as a file or an HDF5 dataset:

.. code-block:: python

   blob = za.tobytes()
   za2 = ZfpArray.frombytes(blob)      # ready for random access again

   import h5py
   with h5py.File("data.h5", "w") as f:
       f["za"] = np.frombuffer(blob, dtype=np.uint8)
   with h5py.File("data.h5", "r") as f:
       za3 = ZfpArray.frombytes(f["za"][()])

:doc:`random_access` covers indexing and the limits of compressed arrays.
