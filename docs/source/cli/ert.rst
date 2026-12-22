.. _cli-ert:

watex ert
=========

.. rst-class:: wx-app-lead

Find the section of the resistivity under a line of electrodes.

First run
---------

.. code-block:: console

   $ watex example ert line.csv
   Written: line.csv
   $ watex ert line.csv --view all --figure all.png
   Electrical resistivity tomography
     misfit      3.071 %
     abs_error   3.615 %
     n_data      378
     n_doubtful  20
     n_iter      8
   Written: all.png

The example is **simulated**: 32 electrodes every 5 m, on a ground of 200 ohm.m that holds two bodies
of 30 ohm.m, between 35 and 60 m and between 95 and 120 m.

.. figure:: /images/cli/ert_all.png
   :alt: Measured section, calculated section and section of the ground.
   :align: center
   :width: 100%

   Measured, calculated, and the ground that explains them. The two bodies are at the right places.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Result
     - Meaning
   * - ``misfit``
     - Difference between the measured and the calculated values. Bad measurements count less.
   * - ``abs_error``
     - The same difference in absolute value, close to the "Abs. error" of Res2dinv
   * - ``n_data``, ``n_doubtful``
     - Number of measurements, and of those that do not fit the others
   * - ``n_iter``
     - Number of iterations

The file
--------

A Res2dinv file (``.dat``), a ``.WDA`` file (Wenner array), or a table with the positions ``a``, ``b``,
``m`` and ``n`` (m) and a ``resistance`` or a ``resistivity``. Leave ``b`` out when it is very far.

When the ground is not flat, give a table with ``x`` and ``elevation`` (m):

.. code-block:: bash

   watex ert line.dat --topography elevation.csv --stations --figure section.png

Views of the figure
-------------------

``--view`` draws one view, or several with commas:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - View
     - What it shows
   * - ``section``
     - The ground. This is the default.
   * - ``measured``, ``calculated``
     - The apparent resistivity, measured or from the model
   * - ``misfit``
     - Where the model does not fit, to find bad electrodes
   * - ``coverage``
     - Where the measurements say something. Do not interpret the rest.
   * - ``all``
     - Measured, calculated and section

Sharp limits
------------

``--style blocky`` suits a clear limit, such as fresh rock under weathered rock:

.. code-block:: console

   $ watex ert line.csv --style blocky --stations --view section,coverage --figure blocky.png --table blocks.csv
   Electrical resistivity tomography
     misfit      3.069 %
     abs_error   3.409 %
     n_data      378
     n_doubtful  18
     n_iter      7
   Written: blocks.csv
   Written: blocky.png

.. figure:: /images/cli/ert_blocky.png
   :alt: Section with sharp limits, above its coverage.
   :align: center
   :width: 100%

   The same line with ``--style blocky``, station names, and the coverage.

``--table`` writes one row for each block, with its place, its depth and its resistivity, for a
GIS or for a spreadsheet.

Options
-------

.. cli-options:: ert

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``Column 'a' not found``
     - The table is not a section, or its columns have other names: ``--columns "C1=a"``.
   * - ``--view needs --figure FILE``
     - Add the file of the figure.
   * - The calculation is long
     - Follow it with ``-v``. A line of 60 electrodes takes about a minute, and a long line with topography several.

.. seealso::

   :ref:`guide-ert` explains the method, and :ref:`guide-ert-settings` each setting. The intervals
   of a zone need Python: :ref:`guide-ert-explore`.
