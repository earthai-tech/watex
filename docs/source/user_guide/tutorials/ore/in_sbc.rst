.. _tutorial-ore-sbc:

Same work in SBC
================

One line
--------

1. Press **Open**, and select the nine files ``L1.csv`` to ``L9.csv``.
2. Open ``L7`` and press **Process**. Take out the bad electrodes and the spikes of the IP. Do the same for the other lines.
3. Press **Topography** to give the elevations, then **Invert**. Choose the resistivity, the chargeability or the kinds of ground in the settings.

All the lines in 3D
-------------------

1. Press **3D**. Then press **Read the places of the lines** in the settings, and choose ``electrodes.csv``.
2. Press **Invert in 3D**. When all the lines have IP, SBC inverts the resistivity and the chargeability.
3. In **Quantity to show**, choose *Chargeability*.

.. figure:: /images/tutorials/ore/sbc.png
   :alt: SBC with the nine lines on the left, the block of the chargeability, and the settings on the right.
   :align: center
   :width: 100%
   :figclass: wx-window

   The nine lines and their chargeability. SBC uses sharp limits here, so the body has stronger colors than in :doc:`model`.

Bodies and boreholes
--------------------

1. In **Bodies to drill**, write 25 in **Chargeability over**, 150 in **Resistivity over** and 2.8 in **Density**.
2. Press **Find the bodies**. The figure shows them, and the tab **Interpretation** has their volume, their tonnage and the boreholes.
3. ``File > Export results`` writes the boreholes as a table (``.csv``), or everything in one Excel file.

.. figure:: /images/tutorials/ore/sbc_bodies.png
   :alt: SBC with an orange body and its inclined borehole, a blue body, their table, and the limits on the right.
   :align: center
   :width: 100%
   :figclass: wx-window

   Body 1 is the ore, with its borehole. Body 2 is measured for 1% only, so it can be false and has no borehole.

The borehole should enter the ore after 38 m and leave it after 126 m. The true ore is from 50 to 102 m. The volume, 1,300,000 m³, is almost three times that of :doc:`model`, with the same limits: only the sharp limits of the inversion are different.
**Try both styles before you give a tonnage.**

More about this window is in :ref:`app-fence`.
