.. _release:

Release of a version
====================

For the person who publishes WATex. A version on PyPI cannot be replaced, only followed by another
one, so a candidate such as ``2.0.0rc1`` goes first. ``pip install watex`` ignores candidates,
and only ``pip install --pre watex`` takes them.

Once, before the first release
------------------------------

PyPI has to know that this repository may publish. In the `settings of the project on PyPI
<https://pypi.org/manage/project/watex/settings/publishing/>`__, add a GitHub publisher with
the owner ``earthai-tech``, the repository ``watex``, the workflow ``release.yml`` and the
environment ``pypi``. No password is kept on GitHub.

Each release
------------

#. Write the version in ``watex/__init__.py``, without ``.dev0``.
#. In the release notes and the :ref:`changelog`, replace "in development" by the date.
#. Push, and wait until all the tests pass.
#. On GitHub, make a release whose tag is ``v`` and the version, for example ``v2.0.0rc1``,
   from the branch ``v2``. Mark a candidate as a pre-release.

The workflow then builds the package, installs it alone in a new environment, tries it, and sends it to
PyPI. It stops if the tag and the version are different.

Trial on your computer
----------------------

These commands make the same files without publishing anything:

.. code-block:: bash

   pip install build twine
   python -m build
   twine check --strict dist/*
