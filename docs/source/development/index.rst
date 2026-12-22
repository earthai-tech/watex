.. _development:

Development
===========

WATex is developed on the branch ``v2`` of `its repository
<https://github.com/earthai-tech/watex>`__. A report of a problem with a small example
is as useful as code: open an `issue <https://github.com/earthai-tech/watex/issues>`__.

Install the package as in :ref:`installation`, with the options ``dev`` and ``docs``.
Three commands say if a change is good:

.. code-block:: bash

   ruff check . && ruff format .
   pytest
   sphinx-build -W docs/source docs/_build/html

The tests run every example of the docstrings and of these pages, and compare the
result with what is written. If your change gives another number, the page has to
change with it. GitHub runs the same commands on Linux and Windows.

A new method
------------

A method of WATex follows the rules that make :ref:`the pattern <quickstart>` the same
everywhere:

- the options go in ``__init__`` and ``fit`` does not change them;
- the results end with an underscore and are listed in ``_results`` with their units;
- what the code decides for the user goes to ``fit_log_``;
- the publication is registered beside the code, with its assumptions, so that
  :func:`~watex.cite` and :ref:`the table of the methods <theory-methods>` find it.

:func:`~watex.check_plugin` tests these rules. Write the method as a
:ref:`plug-in <guide-plugins>` first: it works at once, and joins WATex later without
a change.

.. toctree::
   :maxdepth: 1

   documentation
