.. _cli-ert:

watex ert: resistivity section
==============================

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

What the command does
---------------------

1. It checks each measurement and gives it an error: ``--error``, or that of the file when it is larger.
2. It cuts the ground in blocks, small near the electrodes and larger below, where the line sees less.
3. It calculates what this ground would give, compares it with the measurements, and changes the blocks. It repeats
   this until the misfit is close to the errors.
4. With ``--robust``, the measurements that never fit get less weight. ``n_doubtful`` counts them.

Many grounds explain the same measurements. The command gives the smoothest one, or the one with the fewest
limits with ``--style blocky``.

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

Quality of the section
----------------------

Look at two views before you interpret a section:

.. code-block:: console

   $ watex ert line.csv --view misfit,coverage --figure quality.png
   Electrical resistivity tomography
     misfit      3.071 %
     abs_error   3.615 %
     n_data      378
     n_doubtful  20
     n_iter      8
   Written: quality.png

.. figure:: /images/cli/ert_quality.png
   :alt: Misfit of each measurement, above the coverage of the section.
   :align: center
   :width: 100%

   Above, the misfit of each measurement. Below, the coverage: the ground is well seen where it is high.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - What you see
     - What to think
   * - Misfits without any order
     - The errors are random. The section is as good as the data.
   * - A diagonal line of large misfits
     - One electrode has a bad contact. Remove its measurements.
   * - A corner with a low coverage
     - The line says little there. Do not interpret it, even when the colour is strong.
   * - Many doubtful measurements
     - The file has noise. Check it before you try other settings.

Here the largest misfits are together, just above the two bodies. They are not bad electrodes: the resistivity changes too fast there
for smooth blocks. Compare with ``--no-robust``, which keeps the full weight of all the measurements:

.. code-block:: console

   $ watex ert line.csv --no-robust
   Electrical resistivity tomography
     misfit      2.887 %
     abs_error   2.264 %
     n_data      378
     n_doubtful  0
     n_iter      8

No measurement is doubtful any more, and the ``abs_error`` is smaller. So when the doubtful measurements are
together, try this before you remove them.

Horizontal or vertical structures
---------------------------------

``--flatness`` says what you expect. Give 2 to 5 for layers, and 0.2 to 0.5 for dikes and fractures. Here is the same
line with 3:

.. code-block:: console

   $ watex ert line.csv --flatness 3 --figure flat.png
   Electrical resistivity tomography
     misfit      3.061 %
     abs_error   2.745 %
     n_data      378
     n_doubtful  11
     n_iter      7
   Written: flat.png

.. figure:: /images/cli/ert_flat.png
   :alt: The two bodies, almost as before.
   :align: center
   :width: 100%

   The same data with ``--flatness 3``. The two bodies hardly move, because the measurements hold them well.

The misfit is as good as before. When two settings give the same misfit but not the same ground, the measurements cannot
choose, so only believe what both sections show.

Error of the measurements
-------------------------

``--error`` decides how far the command goes:

.. list-table::
   :header-rows: 1
   :widths: 18 16 18 48

   * - ``--error``
     - Misfit
     - Iterations
     - Result
   * - 0.01
     - 2.2%
     - 10
     - It never reaches 1%, and starts to draw the noise.
   * - 0.03
     - 3.1%
     - 8
     - The default. The noise of this example is close to it.
   * - 0.08
     - 7.7%
     - 5
     - It stops too early, and the contrasts are weak.

When the misfit stays far above the error, do not lower the error. Look for bad measurements, or raise it to what the
data really are.

Another solver
--------------

``--solver pygimli`` or ``--solver simpeg`` computes the voltages with another program, to check the result. It needs its
package, and more time:

.. code-block:: bash

   pip install pygimli
   watex ert line.csv --solver pygimli --figure check.png

:ref:`guide-solvers` compares the three on one line.

The table of blocks
-------------------

``--table`` writes one row for each block:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Column
     - Meaning
   * - ``x``
     - Distance of its centre along the line (m)
   * - ``depth``, ``elevation``
     - Depth under the ground, and height with ``--topography`` (m)
   * - ``resistivity``
     - Resistivity (ohm.m)
   * - ``coverage``
     - How well the line sees it. Leave out the lowest values in a map.

Options
-------

.. cli-options:: ert

The same in Python
------------------

.. code-block:: python

   import watex as wx

   ert = wx.ERT(style="blocky", error=0.03)
   ert.fit("line.csv", topography=None)
   print(ert.summary())
   ert.plot(["section", "coverage"], stations=True)
   ert.section_          # the table of blocks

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
   * - The two bodies are at the right place, but weaker than expected
     - This is normal: a smooth section spreads a body. Try ``--style blocky``.
   * - The misfit stays far above ``--error``
     - Look at ``--view misfit``. One bad electrode is the usual reason.

.. seealso::

   :ref:`guide-ert` explains the method, and :ref:`guide-ert-settings` each setting. The intervals
   of a zone need Python: :ref:`guide-ert-explore`.
