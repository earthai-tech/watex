.. _installation:

Installation
============

WATex is on `PyPI <https://pypi.org/project/watex/>`__, so ``pip`` installs it.

Requirements
------------

- Python 3.11 or later. ``python --version`` gives yours.
- Windows, Linux or macOS.

NumPy, SciPy, pandas, scikit-learn, matplotlib and openpyxl are installed with WATex.

.. warning::

   With Python 3.9 or 3.10, ``pip install watex`` gives version 0.3 without a warning. Its
   functions have other names, and the examples of these pages do not work with it.

Installation with pip
---------------------

Use an environment of its own, so that WATex does not change your other projects:

.. code-block:: bash

   python -m venv watex-env
   source watex-env/bin/activate
   pip install watex

In Git Bash on Windows, the second line is ``source watex-env/Scripts/activate``.

Installation with conda
-----------------------

With Anaconda, Miniconda or Miniforge, conda makes the environment and ``pip`` installs WATex
in it. This also works when your own Python is before 3.11, as in an old Anaconda:

.. code-block:: bash

   conda create -n watex python=3.12
   conda activate watex
   pip install watex

.. warning::

   Do not use ``conda install -c conda-forge watex`` for now. conda-forge still has version
   0.3.3 of 2024, which does not install with a recent Python.

Check of the installation
-------------------------

.. code-block:: pycon

   >>> import watex as wx
   >>> wx.__version__  # doctest: +SKIP
   >>> wx.ResistivityProfiling()
   ResistivityProfiling()

Optional packages
-----------------

WATex works without them. Install one when you need what it adds:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Command
     - What it adds
   * - ``pip install pyproj``
     - Changes coordinates, for example from UTM to longitude and latitude
   * - ``pip install pygimli``
     - A second solver for ERT, IP, SIP and SSIP. See :ref:`guide-solvers`
   * - ``pip install simpeg``
     - A third solver, for the same methods

.. _installation-code:

Installation to change the code
-------------------------------

Take the whole repository, and install it so that your changes work at once:

.. code-block:: bash

   git clone -b v2 https://github.com/earthai-tech/watex.git
   cd watex
   pip install -e ".[dev,docs]"
   pytest

:ref:`development` says how a change is tested and documented.

Update
------

.. code-block:: bash

   pip install --upgrade watex

The next version is prepared on the branch ``v2``. This takes it before its release, and needs
`Git <https://git-scm.com>`__:

.. code-block:: bash

   pip install --upgrade --force-reinstall --no-deps "git+https://github.com/earthai-tech/watex@v2"

With a clone of the repository, ``git pull`` is enough. The :ref:`changelog` lists what is
new.

Common problems
---------------

.. list-table::
   :header-rows: 1
   :widths: 46 54

   * - Message
     - Solution
   * - ``requires a different Python: 3.9.13 not in '>=3.11'``
     - Make an environment with a newer Python, as above with conda
   * - ``Cannot find command 'git'``
     - Install Git, then open a new terminal
   * - ``module 'watex' has no attribute 'ERT'``
     - This is version 0.3. Use Python 3.11 or later, then ``pip install --upgrade watex``
   * - conda says that ``matplotlib-base 3.5.3`` does not exist, or cannot be installed
     - conda takes version 0.3 from conda-forge. Use ``pip install watex`` in the environment,
       as above
   * - ``No module named 'watex'``
     - The environment is not active in this terminal
