.. _app-sp:

Self-potential (SP)
===================

Where does the water move? A leak or a spring makes a small voltage at the surface. You measure it with two electrodes and a
voltmeter, without any current. SBC finds the place where the water leaves or arrives.

Open a table with the station (m) and the potential (mV). If it has several lines, SBC makes one profile for each. Then press
**Calculate** (F5).

.. figure:: /images/app/sp_water_flow.png
   :alt: The potentials of a dam, its resistivity, and a blue zone where the water leaves.
   :align: center
   :width: 100%
   :figclass: wx-window

   A simulated dam. The water leaves in the blue zone, at 79 m. The true leak is from 75 to 82 m.

To try it, choose ``File > Examples > Simulated SP over a leak``.

With the ERT line of the same place
-----------------------------------

1. Open the ERT, IP or SIP line too.
2. Open the self-potential, and choose this line in **Line of the same place**. The two must start at the same place.
3. Press **Calculate**. SBC inverts the line first if that was not done.

A blue zone is where the water leaves, such as a leak. A red one is where it arrives, such as a spring. When the line changes, SBC
asks you to calculate again.

Without a line, write one resistivity for all the ground. The water flow is then less exact.

.. note::

   The place along the line is surer than the depth. In the example, the leak is from 5 to 9 m deep, and SBC finds it at 12 m.

Without any resistivity
-----------------------

SBC looks for simple sources: spheres and cylinders, with their place and their depth, and removes the drift along the line. This is
good for one clear anomaly. When the sources cancel each other, SBC says so, and you must not use them.

What can be wrong
-----------------

- Pipes, other metal and ore make a self-potential too.
- The potentials must be in millivolts, all against the same electrode.
- The signs are the usual ones, with fresh water.

The tools **Sources** and **Water flow** are in the :ref:`kinds of work <app-works>` *SP*. *Landfill* and *Monitor* have **Water flow**
too. The chapter :ref:`guide-self-potential` explains the method, and :ref:`guide-sp-resistivity` shows why the resistivity
matters.
