.. _tutorial-landslide-water:

Where the water goes down
=========================

Water that moves in the ground makes a small voltage at the surface, the self-potential. It becomes more negative where the water goes down.

Lowest self-potential
---------------------

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> points = pd.read_csv("potential.csv")
   >>> points.nsmallest(3, "potential").round(1)
        easting   northing  potential
   55  563140.5  3809351.3      -23.5
   48  563129.5  3809352.7      -15.7
   42  563065.4  3809277.9      -15.5

One point is much lower than all the others. Find it on ``L1``:

.. code-block:: pycon

   >>> electrodes = pd.read_csv("electrodes.csv")
   >>> path = electrodes[electrodes["line"] == "L1"].reset_index(drop=True)
   >>> steps = np.hypot(path["easting"].diff(), path["northing"].diff())
   >>> path["x"] = steps.fillna(0).cumsum()
   >>> lowest = points.loc[points["potential"].idxmin()]
   >>> away = np.hypot(
   ...     path["easting"] - lowest["easting"],
   ...     path["northing"] - lowest["northing"],
   ... )
   >>> print(f"{path['x'][away.idxmin()]:.0f} m on L1, {away.min():.1f} m from it")
   93 m on L1, 0.3 m from it

Mark in the figure
------------------

``marks`` draws on a section what you know from elsewhere. One point gives a vertical line down to its depth:

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> lines = {}
   >>> for name, places in electrodes.groupby("line"):
   ...     survey = wx.read_ert(f"{name}.csv").with_electrodes(places)
   ...     lines[name] = (wx.ERT().fit(survey), places)
   >>> view = wx.View3D(lines, marks={"Water goes down": {"L1": [(93, 12)]}})
   >>> ax = view.plot()

.. figure:: /images/tutorials/landslide/sections.png
   :alt: The four sections with a dashed line at 93 m on L1, in the conductive part.
   :align: center
   :width: 100%

   The place of the lowest self-potential, on the four lines.

Answer
------

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - Question
     - This tutorial
     - Paper
   * - Main place where the water goes down
     - 93 m on ``L1``, in the conductive zone
     - The same place, near the main scarp
   * - A second place
     - Low values between 29 and 39 m, but the lines disagree there
     - Near 30 m, less certain
   * - Resistivity alone
     - Not enough: the wet ground and the mudstone have the same colors
     - ERT gives the shape, and the self-potential gives the flow

A drain or a borehole for a water level should be tried first near 93 m on ``L1``. Two methods that measure different things agree there, and that is worth more than any color.

.. admonition:: Limits of the study

   - One value of the self-potential makes most of the answer. Measure around it again before you dig.
   - Each line is inverted alone, in two dimensions. On a slope, a body beside the line can appear under it.
   - No borehole is in the files, so the limit between the wet ground and the mudstone is not known.

Next step: :ref:`the self-potential of a line <guide-self-potential>` gives the depth of a flow, and :ref:`guide-ip` can separate wet sand from clay.

.. code-dropdown:: /../scripts/generate_tutorial_landslide.py
   :language: python
   :title: View the script of the figures of this tutorial
