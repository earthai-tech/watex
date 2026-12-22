.. _app-install:

Download and start SBC
======================

On Windows, SBC is a folder with a program: it needs no Python and no installation. On Linux
and macOS, or if you already use Python, install it like a package.

Windows, without Python
-----------------------

GitHub builds the program after each change of SBC, then opens it and calculates its examples.

1. Sign in to `GitHub <https://github.com/login>`__. An account is free, and GitHub asks for
   it before a download of this kind.
2. Open the `list of the builds
   <https://github.com/earthai-tech/watex/actions/workflows/sbc.yml?query=branch%3Av2+is%3Asuccess>`__,
   and choose the first one.
3. At the bottom of the page, under *Artifacts*, press **SBC for Windows** (about 120 MB).
4. Extract the whole folder, then open ``SBC.exe``.

.. note::

   The program is not signed yet, so Windows can show the message "Windows protected your PC"
   the first time. Press *More info*, then *Run anyway*. Do this only for a copy that comes from
   the page above.

If ``SBC.exe`` does not start, look first if it is still inside the ``.zip`` file: it needs the
other files of its folder.

With Python
-----------

You need Python 3.11 or later, and Git. Start with a copy of WATex:

.. code-block:: bash

   git clone -b v2 https://github.com/earthai-tech/watex
   cd watex
   pip install -e . -e ./sbc
   sbc

The last line opens the window. It also accepts files, such as ``sbc my_line.dat`` or
``sbc my_project.sbc``.

New versions
------------

On Windows, download the new folder and delete the old one. Your projects are not in it. With
Python, run ``git pull`` in the folder ``watex``. ``Help > About SBC`` gives the version that you
use, and the :ref:`changelog <changelog>` says what is new.

Next step: :ref:`app-first-line`.
