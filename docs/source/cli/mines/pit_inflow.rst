.. _cli-pit-inflow:

watex pit-inflow: water that enters a pit
=========================================

.. rst-class:: wx-app-lead

Estimate the water that a mine must pump. This command reads no file.

First run
---------

Give the pit and its ground. With two conductivities, the flow has a range:

.. code-block:: console

   $ watex pit-inflow --radius 150 --depth 50 --conductivity 3e-7,3e-6 --recharge 100 --floor-conductivity 1e-7 --rain 1200 --well 300 --well 800 --figure pit.png
   Water entering a pit
     flow          1011 m3/day
     low           569.6 m3/day
     high          2108 m3/day
     walls         523.8 m3/day
     floor         259.2 m3/day
     rain          232.2 m3/day
     reach         794.7 m
     conductivity  9.487e-07 m/s
   Water at 300 m falls by 13.3 m
   Water at 800 m falls by 0 m
   Written: pit.png

.. figure:: /images/cli/pit_inflow_pit.png
   :alt: Water table around a pit.
   :align: center
   :width: 85%

   The pit changes the water table up to 795 m from its center.

With ``--flow``, the flow that the mine pumps today, WATex finds the conductivity instead.

Options
-------

.. cli-options:: pit-inflow

The same in Python
------------------

.. code-block:: python

   import watex as wx

   pit = wx.PitInflow(
       radius=150, depth=50, conductivity=(3e-7, 3e-6), recharge=100,
       floor_conductivity=1e-7, rain=1200,
   ).fit()
   pit.drawdown([300, 800])

.. seealso::

   :ref:`guide-pit-inflow` gives the equations.
