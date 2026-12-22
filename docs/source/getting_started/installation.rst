.. _installation:

Installation
============

WATex 2.0 is in development. It needs Python 3.11 or later and works on Windows,
Linux and macOS. Install it from its branch on GitHub, in an environment of its
own:

.. code-block:: bash

   python -m venv watex-env
   source watex-env/bin/activate    # Git Bash on Windows: watex-env/Scripts/activate
   pip install "git+https://github.com/earthai-tech/watex@v2"

.. warning::

   ``pip install watex``, without the address, gives version 0.3. Its functions
   have other names, and the examples of these pages do not work with it.

Check the version in Python:

.. code-block:: pycon

   >>> import watex as wx
   >>> wx.__version__  # doctest: +SKIP
   >>> wx.ResistivityProfiling()
   ResistivityProfiling()

NumPy, SciPy, pandas, scikit-learn, matplotlib and openpyxl come with it. One
option is separate: ``pip install pyproj`` lets WATex convert coordinates.

To change the code
------------------

Take the whole repository, and install it so that your changes work at once:

.. code-block:: bash

   git clone -b v2 https://github.com/earthai-tech/watex.git
   cd watex
   pip install -e ".[dev,docs]"
   pytest

:ref:`development` says how a change is tested and documented.
