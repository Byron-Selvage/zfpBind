Compression Modes
=================

zfp splits an array into blocks of 4\ :sup:`d` values and compresses each block separately. The mode decides how many bits each block gets. Pass :func:`~zfpbind.stream.compress` the arguments of exactly one mode:

.. list-table::
   :header-rows: 1
   :widths: 18 26 56

   * - Mode
     - Example
     - What it sets
   * - Fixed-rate
     - ``rate=8``
     - Bits per value, any positive number. Every block gets the same number of bits, so you know the compressed size in advance. For a given size it is the least accurate mode, and it is the only mode :class:`~zfpbind.array.ZfpArray` supports.
   * - Fixed-precision
     - ``precision=24``
     - Bit planes kept per block, from 1 to 64. Keeping more bit planes lowers the relative error.
   * - Fixed-accuracy
     - ``tolerance=1e-4``
     - Largest absolute error allowed, zero or more. zfp rounds it down to a power of two. Floating-point data only.
   * - Reversible
     - ``reversible=True``
     - Lossless compression. NaN and infinity come back unchanged.
   * - Expert
     - ``maxprec=20, maxbits=512``
     - zfp's underlying parameters ``minbits``, ``maxbits``, ``maxprec`` and ``minexp``. Any you leave out take zfp's defaults (:data:`~zfpbind.modes.EXPERT_DEFAULTS`).

zfp's `documentation <https://zfp.readthedocs.io/en/latest/modes.html>`__ explains how each mode works.

Supported Data
--------------

:func:`~zfpbind.stream.compress` takes ``float32``, ``float64``, ``int32`` and ``int64`` arrays with 1 to 4 dimensions and at least one element. Any other dtype raises ``TypeError``. zfpBind doesn't cast data for you, so convert smaller integer types such as ``int16`` to ``int32`` first, as zfp's FAQ recommends.

The memory layout doesn't matter. zfp reads strided, transposed and Fortran-ordered arrays in place, and zfpBind converts arrays in non-native byte order.

zfp Limitations
---------------

zfpBind keeps zfp's behavior in these cases.

For integer data:

* zfp ignores ``tolerance``, so fixed-accuracy mode doesn't apply.
* Lossy modes need :math:`|x| < 2^{30}` for ``int32`` and :math:`|x| < 2^{62}` for ``int64``. Values outside that range can come back wrong. Reversible mode handles the full range.
* ``precision`` counts bit planes from the top of that range, so small ``int64`` values need a high precision or they decompress to zero.

For streams:

* A stream uses the byte order of the machine that wrote it, so it can't move between little- and big-endian machines.
* In expert mode, ``minbits=0`` is stored as ``1`` in the header.
