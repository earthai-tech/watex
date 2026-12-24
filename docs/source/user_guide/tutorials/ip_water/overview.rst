.. _tutorial-ip-water-overview:

Site, files and steps
=====================

A village needs a borehole on granite. Water is looked for where the rock is weathered or broken, and there the resistivity is low. But clay has a low resistivity too, and it gives almost no water. The
resistivity alone can not tell one from the other.

The induced polarization (IP) helps. Clay keeps an electrical charge for a moment after the current stops, and clean sand or broken rock keep very little. Many resistivity meters measure it at the same
time as the resistivity, on the same electrodes.

.. figure:: /images/tutorials/ip_water/ip.png
   :alt: Resistivity with two conductive hollows, chargeability with only one of them, and normalized polarization.
   :align: center
   :width: 85%

   The result. Two hollows have a low resistivity, at the top. Only the left one has a high chargeability, in the middle.

The site is simulated, so the true answer is known: the left hollow is clay, and the right one is sand and broken rock with water. Their resistivities are 42 and 48 ohm.m, almost the same.

Files
-----

- :download:`line.csv <data/line.csv>`: the places of the electrodes ``a``, ``b``, ``m`` and ``n`` on the line (m), the ``resistance`` (ohm) and the ``chargeability`` (mV/V). The array is that of Schlumberger,
  with 48 electrodes every 10 m.
- :download:`topography.csv <data/topography.csv>`: the ``elevation`` at each electrode (m).

Put them in one folder, and start Python there.

Steps
-----

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Page
     - Result
   * - :doc:`section`
     - The line cleaned, and the two hollows in the resistivity
   * - :doc:`decision`
     - The hollow that is not clay, the place to drill, and what the IP does not say
   * - :doc:`in_sbc`
     - The same work without Python

A shorter example is in :ref:`example-water-or-clay`.
