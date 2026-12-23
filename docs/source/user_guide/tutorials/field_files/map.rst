.. _tutorial-field-files-map:

Map of the gradient lines
=========================

In a gradient array, A and B stay far apart, and M and N visit parallel lines between them. The instrument makes one file for each line. Give the list to :func:`~watex.read_gradient`:

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> files = [f"G{y}.bin" for y in (-80, -40, 0, 40, 80)]
   >>> survey = wx.read_gradient(files)
   >>> survey.groupby("line")["resistivity"].agg(["size", "min", "median"]).round()
          size    min  median
   line
   -80.0    20  234.0  1203.0
   -40.0    20  352.0  1184.0
    0.0     20  347.0  1221.0
    40.0    20  448.0  1228.0
    80.0    20  470.0  1219.0

The distance of each line and the station come from the electrodes of the file, so nothing depends on its name. Line 0 is L1, and station 0 is at 195 m of this line.

Check of the geometry
---------------------

The instrument computed the resistivity with the AB and MN that the operator typed. Compute it again with those of your notebook. If the two differ, one of the distances is wrong:

.. code-block:: pycon

   >>> again = wx.read_gradient(files, ab=400, mn=10)
   >>> float((again["resistivity"] / survey["resistivity"] - 1).abs().max()) < 0.001
   True

Axis of the fracture
--------------------

.. code-block:: pycon

   >>> found = wx.ResistivityMap().fit(survey)
   >>> found.axes_[["kind", "n_lines", "first_line", "last_line"]].head(1)
            kind  n_lines  first_line  last_line
   0  conductive        5       -80.0       80.0

.. figure:: /images/tutorials/field_files/map.png
   :alt: Map of five lines with a conductive axis that crosses all of them obliquely.
   :align: center
   :width: 75%

   The conductive axis crosses the five lines. The star is the station of L1, and the triangle is the first place that WATex would check with the map alone.

The low of the map goes through station -5 of line 0, which is 190 m on L1. The triangle, on line -40, has no profile and no sounding yet, so L1 stays the first choice:

.. list-table:: Drilling proposal
   :header-rows: 1
   :widths: 30 70

   * - Question
     - Answer
   * - Where
     - L1, station 190 m, with the coordinates of :doc:`the GPS <profiles>`
   * - Second choice
     - L2, station 210 m, on the same axis
   * - Weathered zone
     - Down to 19 to 25 m
   * - What to look for
     - Water in the fractures of the rock, below the weathered zone
   * - Not known
     - The flow, and the depth of the fractures
