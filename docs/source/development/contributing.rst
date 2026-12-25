.. _contributing:

Contribution to the code
========================

WATex is developed on the branch ``v2`` of `its repository
<https://github.com/earthai-tech/watex>`__.

Report of a problem
-------------------

A report with a small example is as useful as code. Open an `issue
<https://github.com/earthai-tech/watex/issues>`__ with the version of WATex, the lines
that you typed and the whole message. Do not attach field data that are private: a few
invented rows are enough.

Check of a change
-----------------

Install the package from a clone, as in :ref:`installation-code`. Three commands say if a
change is good:

.. code-block:: bash

   ruff check . && ruff format .
   pytest
   sphinx-build -W docs/source docs/_build/html

The tests run every example of the docstrings and of these pages, and compare the
result with what is written. If your change gives another number, the page has to
change with it.

Pull request
------------

Send it to the branch ``v2``. It holds the code, its tests, its page in the user guide and
one line in the :ref:`changelog`.

One workflow of GitHub, ``checks``, runs the same commands. On a pull request it is short: Linux,
the documentation, and SBC if the change touches it. A new commit stops the check of the one
before, and the merge stops what still runs. A push without a pull request starts nothing. After
a merge, ``v2`` gets the complete check, with Windows and the programs of SBC. When several pull
requests are merged one after the other, only the last one waits for it. The line ``all`` says
if everything passed.
