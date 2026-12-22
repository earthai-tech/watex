.. _writing-docs:

Writing of the documentation
============================

A page goes from a question of the field to a result that the reader can use. The
complete rules are in `the guidelines
<https://github.com/earthai-tech/watex/blob/v2/docs/GUIDELINES.md>`__. These are the
ones that are forgotten most often:

- Explain why before how, and say what a result means after you show it.
- Write the examples as ``pycon`` sessions, with the output that Python really gives.
- Use the example data of WATex or a simulated ground, with a fixed ``random_state``.
- Give each symbol of an equation its name and its unit, and a label that starts with
  ``eq-``.
- Say where the method stops being valid, near the method.

Build the site
--------------

.. code-block:: bash

   pip install -e ".[docs,dev]"
   sphinx-build -W docs/source docs/_build/html

Open ``docs/_build/html/index.html`` to see it. ``-W`` stops at the first warning, such
as a link to a page that does not exist. Without internet, set
``WATEX_DOCS_OFFLINE=1`` first.

Test a page
-----------

.. code-block:: bash

   pytest docs/source/user_guide/resistivity/ert.rst

An output that is not the same is an error, with both versions in the report. Leave an
example out of the test, with ``# doctest: +SKIP``, only if it needs a file that is not
in WATex.

Draw a figure
-------------

Each page with figures has one script in ``docs/scripts``, which stands alone and saves
its figures in ``docs/source/images``:

.. code-block:: bash

   python docs/scripts/generate_user_guide_ert.py

The end of the page shows this script with the directive ``code-dropdown``. It takes
the options of ``literalinclude`` and a ``title``:

.. code-block:: rst

   .. code-dropdown:: /../scripts/generate_user_guide_ert.py
      :language: python
      :title: View the script of the figure on this page

Colors
------

The colors of the site are at the top of ``docs/source/_static/css/watex.css``, once for
the light theme and once for the dark one. The rest of the style uses these names, so a
new palette is a change of a few lines.
