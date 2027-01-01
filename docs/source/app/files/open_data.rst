.. _app-open:

Opening data
============

Drop a file on the window, and SBC finds out what it holds. You can also press **Open**, and select
several files together.

Formats
-------

.. list-table::
   :header-rows: 1
   :widths: 22 44 34

   * - Data
     - Formats
     - Columns of a table
   * - Soundings
     - CSV, text, Excel, WinSev ``.ws3``
     - AB/2, resistivity; MN/2 if you have it
   * - Profiles
     - CSV, text, Excel
     - Station, resistivity; coordinates if you have them
   * - Several profiles in one file
     - CSV, text, Excel
     - The same, with a column for the line, and for the village if there are several
   * - Maps of parallel lines
     - CSV, text, Excel
     - Line, station, and a resistivity; chargeability, voltage, current, coordinates
   * - Maps of Geosoft Oasis montaj
     - ``.gdb`` database, or ``.xyz``
     - Line, station, and a resistivity, as above
   * - Boreholes
     - CSV, text, Excel
     - Name and coordinates; flow, depths, water level
   * - ERT and IP lines
     - Res2dinv ``.dat``, ``.WDA``, pyGIMLi ``.data`` or ``.ohm``, UBC-GIF ``.obs``, or a table
     - A, B, M, N, and a resistance or a resistivity; chargeability or phase for IP
   * - SIP lines
     - One Res2dinv ``.dat`` for each frequency, or a table
     - The same, with ``frequency`` and ``phase``
   * - SSIP lines
     - ``.SRS`` recordings, or their folder
     -
   * - Soundings, profiles and lines of a Syscal
     - ``.bin``, ``.binx``, or the text that Prosys exports
     - None to choose: the electrodes say what it is
   * - Topography
     - CSV, text, Excel, or Garmin GPS text, in :ref:`its own window <app-topography>`
     - Distance, elevation

If an Excel file has several sheets, SBC asks which one to open.

Files that belong together
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - You open together
     - You get
   * - All the ``.SRS`` files of a folder
     - One SSIP line
   * - Res2dinv files of one line, at several frequencies
     - One SIP line
   * - Res2dinv files of several lines
     - One item for each line
   * - Three gradient lines or more of a Syscal
     - One map
   * - Tables
     - One item or more for each file

Choose the columns
------------------

When the names of the columns are not clear, SBC shows the table and asks.

.. figure:: /images/app/columns_window.png
   :alt: A table without clear names, and the choice of its columns.
   :align: center
   :width: 65%
   :figclass: wx-window

   A sounding whose columns have no useful name.

1. Say what the file holds: a sounding, a profile, a map, a table of boreholes or a line.
2. Choose the column of each value. ``Find it`` lets SBC look for it.
3. For a sounding, say if the ``Distances of the table`` are AB/2 and MN/2, AB/2 and MN, or AB and MN. A
   wrong choice changes the depths.

If a choice is not possible, SBC says why and asks again.

``File > Open data as`` is useful when SBC takes a file for something else, for example a profile for
a sounding.

Try the examples
----------------

``File > Examples`` has eleven sets of data:

.. list-table::
   :header-rows: 1
   :widths: 44 56

   * - Example
     - What to learn with it
   * - Four soundings of Boundiali
     - Layers, equivalent models, section between soundings
   * - Three profiles of Gbalo
     - The choice of a drilling station
   * - Simulated ERT and IP line
     - Water or clay, in the :ref:`first inversion <app-first-line>`
   * - Simulated SSIP line on a hill
     - Topography, and the coupling between the cables
   * - Simulated map of eleven lines
     - Resistivity and chargeability of a whole :ref:`zone <app-map>`
   * - Simulated profiles over a contact
     - The :ref:`shapes that continue <app-map-shapes>` over eight lines
   * - Simulated ERT lines that cross
     - Four lines over a buried channel, to see :ref:`in 3D <app-fence>`
   * - Simulated ERT lines in parallel
     - Five close lines over gravel, for one inversion :ref:`in 3D <app-fence>`
   * - Simulated quarry
     - Four lines, four boreholes and a permit, for the volume of a :ref:`quarry <app-quarry>`
   * - Simulated ore with boreholes
     - Five IP lines and five boreholes with their copper, for the :ref:`tonnes and the grade <app-ore-grade>`
   * - Simulated quarry on the map
     - The same quarry at an invented place near Tiassalé, for the :ref:`map <app-space>`
   * - Simulated dam with a leak
     - A line measured in 14 months, for the :ref:`monitoring <app-monitoring>`

The tutorial :ref:`tutorial-field-files` opens the files of an instrument, step by step.

SBC reads your files and never changes them. :ref:`app-other-software` says how to bring those of another
program.
