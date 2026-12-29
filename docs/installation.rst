Installation
============

zfpBind needs Python 3.10 or newer and NumPy. zfp is compiled into zfpBind, so you don't need to install it separately.

From PyPI
---------

.. code-block:: bash

   pip install zfpbind

Prebuilt wheels are available for Linux, macOS and Windows.

From Source
-----------

Building from source needs a C and C++ compiler: MSVC (Visual Studio Build Tools) on Windows, the Xcode command line tools on macOS, or GCC or Clang on Linux. The build installs Cython automatically.

zfp is a git submodule in ``extern/zfp``, at commit ``f55520c`` (December 2026) on zfp's ``develop`` branch. The last zfp release, 1.0.1, is from December 2023, and develop has since fixed bugs that affect zfpBind, including a buffer size miscalculation for arrays over about 512 MB compressed. The stream format is the same as in 1.0.1, and zfp still reports its version as 1.0.1.

Clone with ``--recursive`` to fetch zfp:

.. code-block:: bash

   git clone --recursive https://github.com/Byron-Selvage/zfpBind.git
   cd zfpBind
   pip install -e ".[dev]"

If you cloned without ``--recursive``, fetch zfp with:

.. code-block:: bash

   git submodule update --init

``pip install -e .`` compiles the extension and installs zfpBind in editable mode. Changes to the ``.py`` files take effect immediately. After changing ``_core.pyx``, ``_zfp.pxd``, ``_zfparray.hpp`` or ``_zfpstream.hpp``, run ``pip install -e .`` again to recompile.

Run the tests and the linter from the repository root:

.. code-block:: bash

   pytest
   ruff check .

Build the Documentation
-----------------------

The documentation uses Sphinx. It needs zfpBind installed as above, because the API reference imports the compiled extension:

.. code-block:: bash

   sphinx-build docs docs/_build/html

Then open ``docs/_build/html/index.html`` in a browser. The build runs the example notebooks, and the benchmark notebook needs zfpy, which the ``dev`` extras install on Python 3.11 and newer. Results are cached, so later builds only rerun notebooks that changed. CI builds with ``--fail-on-warning``, so add that flag before pushing changes to the documentation. ``make -C docs html`` (macOS and Linux) and ``docs\make.bat html`` (Windows) run the same build.

Update zfp
----------

To move to a newer zfp release or commit, check it out in the submodule and commit the change:

.. code-block:: bash

   cd extern/zfp
   git fetch --tags
   git checkout <tag-or-commit>
   cd ../..
   git add extern/zfp
   git commit -m "Update zfp to <tag-or-commit>"

Check the Installation
----------------------

.. code-block:: python

   import zfpbind

   print(zfpbind.__version__, "using zfp", zfpbind.ZFP_VERSION)
