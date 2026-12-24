.. _tutorial-landslide-lines:

Four lines at their true places
===============================

The instrument supposed one electrode each 2 m on ``L1``, and each metre on the other lines. On a slope, it is never exact. The team surveyed each electrode, so the true places are known.

Places of the electrodes
------------------------

Read a line as usual, then give it the surveyed places:

.. code-block:: pycon

   >>> import warnings
   >>> import pandas as pd
   >>> import watex as wx
   >>> warnings.simplefilter("ignore")
   >>> electrodes = pd.read_csv("electrodes.csv")
   >>> electrodes.head(2)
     line      easting     northing  elevation
   0   L1  563073.5958  3809286.652  1466.5758
   1   L1  563074.9812  3809288.026  1467.0695
   >>> surveys = {}
   >>> for name, places in electrodes.groupby("line"):
   ...     line = wx.read_ert(f"{name}.csv")
   ...     surveys[name] = line.with_electrodes(places)
   >>> surveys["L1"]
   ElectricalSurvey(570 measurements, 60 electrodes from 0 to 121.344 m)
   >>> print(surveys["L1"].log[-1])
   The electrodes are at their surveyed places, up to 3.5 m from the distances of the file.

``with_electrodes`` needs one row for each electrode, in the order of the line. It calculates the horizontal distances and takes the elevations, so nothing else is needed for the topography.

The instrument measured a voltage and a current, and these do not change. Its apparent resistivity does, because it depends on the distances. WATex calculates it again. If you only
correct the distances in the file and keep the old resistivity, the inversion of ``L1`` fits worse: RMS 5.4% instead of 4.8%.

Inversion of each line
----------------------

.. code-block:: pycon

   >>> models = {n: wx.ERT().fit(s) for n, s in surveys.items()}
   >>> for name, model in models.items():
   ...     print(name, len(surveys[name]), "values, RMS", round(model.misfit_, 1), "%")
   L1 570 values, RMS 4.8 %
   L2 57 values, RMS 2.8 %
   L3 135 values, RMS 2.8 %
   L4 135 values, RMS 3.1 %
   >>> ax = models["L1"].plot("section")

.. figure:: /images/tutorials/landslide/line.png
   :alt: Section of the line L1 up the slope, resistive near the surface in the lower half and conductive below.
   :align: center
   :width: 100%

   The line L1, from the foot of the slope to the top.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - What you see
     - What it can be
   * - Red, at the surface, from 0 to 75 m
     - Dry and loose ground of the slide
   * - Blue, under 2 to 4 m, from 50 m to the top
     - Wet ground, or mudstone. Both conduct the current

From this section alone, nobody can say where the water flows: the blue goes on for 70 m. The three short lines and the self-potential help.
