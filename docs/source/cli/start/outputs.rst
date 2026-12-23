.. _cli-outputs:

Figures and tables
==================

.. rst-class:: wx-app-lead

Keep the results of a command, for a report, a spreadsheet or a map.

Kinds of figures
----------------

The end of the name chooses the kind of file:

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - File
     - Use
   * - ``.png``
     - Reports, slides and web pages, at 200 dots per inch
   * - ``.pdf``, ``.svg``
     - Papers and posters. The lines stay sharp at any size, and the text can be changed in Inkscape or Illustrator.

.. code-block:: console

   $ watex example ert line.csv
   Written: line.csv
   $ watex ert line.csv --figure section.pdf --table section.csv
   Electrical resistivity tomography
     misfit      3.071 %
     abs_error   3.615 %
     n_data      378
     n_doubtful  20
     n_iter      8
   Written: section.csv
   Written: section.pdf

Both files come from the same calculation. Ask for them together, because a section takes time.

One view or several
-------------------

``--view`` chooses what a section shows. With commas, the views share one figure, in your order:

.. code-block:: console

   $ watex ert line.csv --view section --stations --title "Line 1, dry season" --figure one.png
   Electrical resistivity tomography
     misfit      3.071 %
     abs_error   3.615 %
     n_data      378
     n_doubtful  20
     n_iter      8
   Written: one.png

.. figure:: /images/cli/outputs_one.png
   :alt: One section with a title and station names.
   :align: center
   :width: 100%

   One view, with a title and the names of the stations.

``watex ert --help`` lists the views of a method. The page of each command explains them.

What the tables hold
--------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Command
     - One row for each
   * - ``erp``
     - Profile, with the parameters of its anomaly
   * - ``erp-map``
     - Place where an axis crosses a line
   * - ``ves``
     - Layer, with its 95% interval
   * - ``ert``, ``ip``, ``sip``, ``ssip``
     - Block of the section: ``x``, ``depth``, ``elevation`` and the values
   * - ``timelapse``
     - Block, with the change at each date (%)
   * - ``sp``
     - Source
   * - ``sp-section``, ``hydraulic-section``
     - Block
   * - ``inflows``
     - Slice of the depth
   * - ``pumping``, ``step-test``
     - Test
   * - ``water``
     - Sample
   * - ``gaps``, ``turbidity --station``
     - Date of the station
   * - ``flux``
     - Year, or another period with ``--by``
   * - ``rating``
     - River
   * - ``rank``, ``collect``
     - Site

``.xlsx`` in place of ``.csv`` opens directly in Excel, also where Excel expects a semicolon.

A section in a GIS
------------------

``x`` is the distance along the line. When the line is straight, the coordinates of its two ends give
those of each block. This works in a spreadsheet:

.. code-block:: text

   easting  = east_start  + x / length * (east_end  - east_start)
   northing = north_start + x / length * (north_end - north_start)

QGIS then reads the table as points, with ``depth`` or ``elevation`` for the height.

Text on the screen
------------------

``>`` writes the results of the screen in a file, and ``>>`` adds them at its end. This works in all the
terminals:

.. code-block:: bash

   watex ves sounding.csv > sounding.txt

.. seealso::

   In Python, every figure can be changed with Matplotlib: :ref:`figures of a study
   <figures-for-a-report>`.
