.. _tutorial-ip-water-sbc:

Same work in SBC
================

1. Press **Open** and select ``line.csv``. SBC sees the chargeability and chooses the method *Resistivity and IP*.
2. Press **Topography**, and open ``topography.csv``.
3. Press **Process**, and take out the bad electrodes and the spikes of the IP.
4. Press **Invert**. Under **Sections to show**, tick *Resistivity of the ground* and *Polarization of the ground*.

.. figure:: /images/tutorials/ip_water/sbc.png
   :alt: SBC with the resistivity and the chargeability of the line, and the settings on the right.
   :align: center
   :width: 100%
   :figclass: wx-window

   The line before step 3. The messages below say that some chargeabilities do not fit the others: this is the sign to clean them.

Tick *Normalized polarization* too when the rock has a high chargeability: :ref:`guide-ip-clay` explains why.
