.. _release:

Release of a version
====================

For the person who publishes WATex. A version on PyPI cannot be replaced, only followed by another
one, so a candidate such as ``2.0.0rc1`` goes first. ``pip install watex`` ignores candidates,
and only ``pip install --pre watex`` takes them.

Secrets of the repository
-------------------------

The workflows read three secrets, in *Settings, Secrets and variables, Actions* of the
repository on GitHub:

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Name
     - Use
   * - ``TEST_PYPI_API_TOKEN``
     - Sends the package to `TestPyPI <https://test.pypi.org/project/watex/>`__, a copy of
       PyPI made for trials.
   * - ``PYPI_API_TOKEN``
     - Sends the package to `PyPI <https://pypi.org/project/watex/>`__.
   * - ``CODECOV_TOKEN``
     - Sends the coverage of the tests to `Codecov
       <https://codecov.io/gh/earthai-tech/watex>`__, at each check.

Each release
------------

#. Write the version in ``watex/__init__.py``, without ``.dev0``.
#. In the release notes and the :ref:`changelog`, replace "in development" by the date.
#. Push to ``v2``, and wait until the workflow ``checks`` is green there.
#. Push a tag, which is ``v`` and the version:

.. code-block:: bash

   git tag v2.0.0rc1
   git push origin v2.0.0rc1

Only a tag publishes, never a push to a branch. The workflow ``release.yml`` then goes through these steps,
and stops at the first one that fails:

#. It runs all the tests, and builds the package.
#. It compares the tag with the version of the package.
#. It sends the package to TestPyPI, installs it from there and tries it.
#. It sends the same files to PyPI.

Read the Docs builds the site from ``.readthedocs.yaml``. On the day of the final 2.0.0, make this
version the default in its settings. A candidate leaves the pages of 0.3 as the default.

To rehearse without PyPI, use a development version, such as ``2.0.0.dev1`` with the tag
``v2.0.0.dev1``: the workflow stops after TestPyPI.

Trial on your computer
----------------------

These commands make the same files without publishing anything:

.. code-block:: bash

   pip install build twine
   python -m build
   twine check --strict dist/*
