.. _cli:

Command line
============

.. rst-class:: wx-app-lead

Run the methods of WATex in a terminal, without writing any Python. One line reads the file of
the field, does the calculation, and writes the table and the figure.

The command ``watex`` comes with the package, so :ref:`installation` is enough. Here it finds
where to drill on a line:

.. code-block:: console

   $ watex example gbalo line.csv --line 3
   Written: line.csv
   $ watex erp line.csv --constraints 360=road --figure line.png
   Electrical resistivity profiling
     station      320 m
     resistivity  930 ohm.m
     power        30 m
     magnitude    750 ohm.m
     shape        V
     type         NC
     sfi          1.073
     (note: Station 360 is more conductive, but it is within 30 m of a
      constraint.)
   Written: line.png

The first command writes a line of the field, Gbalo in Côte d'Ivoire, in a file. The second one
proposes to drill at 320 m, because the road at 360 m leaves no room at the best station.

Each of the 18 commands has its own page, in four parts. Open a page with its arrow to see what it
explains.

.. toctree::
   :numbered: 3
   :maxdepth: 3
   :class: wx-outline wx-outline-root

   start/index
   surveys/index
   boreholes/index
   tools/index
