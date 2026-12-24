.. _tutorial-ip-water-decision:

Choose the hollow without clay
==============================

Look at the chargeability
-------------------------

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> hills = pd.read_csv("topography.csv")
   >>> work = wx.DataProcessor().fit(
   ...     wx.read_ert("line.csv", topography=hills)
   ... )
   >>> step = work.apply("bad_electrodes")
   >>> step = work.apply("ip_spikes")
   >>> ip = wx.IP().fit(work.data_)
   >>> ax = ip.plot(["section", "ip", "normalized"], title="Line")

.. figure:: /images/tutorials/ip_water/ip.png
   :alt: Resistivity, chargeability and normalized polarization of the line.
   :align: center
   :width: 85%

   From top to bottom: resistivity, chargeability, and chargeability divided by the resistivity.

Compare the two hollows between 10 and 28 m deep:

.. code-block:: pycon

   >>> section = ip.section_
   >>> deep = section[section["depth"].between(10, 28)]
   >>> hollows = {"left": (110, 185), "right": (300, 355)}
   >>> columns = ["resistivity", "chargeability"]
   >>> table = pd.DataFrame(
   ...     {
   ...         name: deep[deep["x"].between(*ends)][columns].median()
   ...         for name, ends in hollows.items()
   ...     }
   ... ).T
   >>> bool(table.loc["left", "chargeability"] > 20)
   True
   >>> bool(table.loc["right", "chargeability"] < 6)
   True

.. list-table::
   :header-rows: 1
   :widths: 25 25 25 25

   * - Hollow
     - Resistivity (ohm.m)
     - Chargeability (mV/V)
     - Truth
   * - Left, 110 to 185 m
     - 70
     - 25
     - Clay
   * - Right, 300 to 355 m
     - 95
     - 4
     - Sand and broken rock, with water

The resistivities are of the same kind, and the chargeability is six times higher at the left. So the first borehole goes in the right hollow, near 330 m.

Know what the IP does not say
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 26 26 48

   * - Resistivity
     - Chargeability
     - Likely ground
   * - Low
     - High
     - Clay, or metal grains such as pyrite
   * - Low
     - Low
     - Weathered or broken rock with water, or salt water
   * - High
     - Low
     - Solid rock, or dry sand
   * - High
     - High
     - Rock with a few grains of clay or metal: see :ref:`guide-ip-clay`

- **The IP does not prove that there is water.** It takes away the places where clay explains the low resistivity.
- A low chargeability does not give the flow of the borehole. This depends on the fractures and on the thickness of the aquifer.
- Salt water also has a low resistivity and a low chargeability. Measure the conductivity of the water in the wells nearby.
- A little clay in an aquifer raises the chargeability. A value between the two of this page needs a sounding or a borehole.
- The IP signal is weak. Use good contacts, and a strong current. :ref:`guide-processing-lines` shows how to clean the data.
