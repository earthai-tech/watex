.. _app-river:

Rivers
======

SBC calculates what a river carries: its suspended matter, and the metals, PAHs and PCBs on it. It estimates the values that are missing, and compares several stations.

.. figure:: /images/app/river_missing.png
   :alt: SBC with a river, the measured and estimated concentrations, the settings and the table.
   :align: center
   :width: 100%
   :figclass: wx-window

   ``File > Examples > Simulated river, with missing data``. The estimated values have another color, with their interval.

Load of a station
-----------------

1. Open the file of the station. It needs a date, a flow (m³/s), and the suspended matter (mg/L) or the turbidity.
2. Look at the measurements. Untick a wrong value: its flow stays, and its concentration is estimated.
3. With a turbidity, press **Read the samples**, and choose the table of the bottles: turbidity and concentration.
4. Press **Calculate**. The first figure is the load of each year.
5. Choose another **Figure**: the floods, the missing data, the months, the turbidity curve.

If you change a setting or a value, the result goes away, because it is not true any more. Press **Calculate** again.

.. important::

   Look at the *Missing data* before you use a total. A year that is mostly estimated is less sure than one that was measured. Without **Estimate the missing values**, a gap counts for nothing, and the
   load is too low.

Contaminants
------------

Press **Read the contaminants**, choose the file of the laboratory, and calculate again.

.. figure:: /images/app/river_limits.png
   :alt: Eight contaminants beside two limits of toxicity, in SBC.
   :align: center
   :width: 100%
   :figclass: wx-window

   Each point is a sample. Right of the red mark, harmful effects are frequent.

If the file has several stations, SBC takes the one with the name of the river. Rename the river with F2 if the names differ. A file of contaminants also opens alone: you get the limits and the trend, but
no load, because the flow is not there.

Budget between stations
-----------------------

Open all the stations, then press **Compare the stations**, or ``Section > Budget between stations``.

.. figure:: /images/app/river_budget.png
   :alt: The loads of three rivers beside the load of the outlet, for four years, in SBC.
   :align: center
   :width: 100%
   :figclass: wx-window

   ``File > Examples > Simulated basin of three rivers``. The bars are the tributaries, and the diamond is the station downstream.

1. Check the **Station downstream**. SBC proposes the one with the largest flow.
2. Tick the **Stations upstream**. Two stations that follow each other on one river would count the same matter twice.
3. In **What to compare**, choose the suspended matter or one contaminant.
4. Press **Calculate**. SBC also calculates the stations that have no result yet.

The status bar gives the answer: *balanced*, *storage* when matter stays on the way, or *other inputs* when something else brings some.

Settings
--------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Setting
     - When to change it
   * - Language of the figure
     - French, for a report in French
   * - Way to estimate
     - Keep *The best one*. The figure *Missing data: the test* shows how it was chosen
   * - Longest gap (days)
     - When a long gap must stay empty
   * - Stations that can help
     - When another station saw the same floods
   * - First month of the year
     - September or October for a hydrological year

The methods are explained in the user guide: :ref:`guide-rivers`. For a study with real data, see :ref:`tutorial-mara`.
