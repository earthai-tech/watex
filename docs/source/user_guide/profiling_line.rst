.. _guide-profiling-line:

ERP: fracture or pocket of clay?
================================

The lowest resistivity of a profile is the best station only if it comes from the rock. A pocket of clay near the
surface can give a lower value, and a dry borehole. This page puts both on one line, and shows
which measurement tells them apart. It ends with the distance between the stations.

Two lows on one line
--------------------

The ground is simulated, so the right answer is known. Under 3 m of soil, the rock has 1000 ohm.m. A
pocket of clay lies from 60 to 75 m, only 4 m deep. A fractured zone goes down from 155 to 170 m. Both have
60 ohm.m:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> def measure(plan):
   ...     mesh = wx.Mesh2D.from_survey(plan)
   ...     rho = mesh.fill(1000)
   ...     rho[mesh.box(depth=(0, 3))] = 300
   ...     rho[mesh.box(x=(60, 75), depth=(0, 4))] = 60
   ...     rho[mesh.box(x=(155, 170), depth=(3, 60))] = 60
   ...     return wx.Ground2D(mesh, rho).simulate(plan, random_state=0)

Measure the line with three lengths of AB, and read the lowest value over each target:

.. code-block:: pycon

   >>> for size in (1, 3, 6):
   ...     plan = wx.make_survey("wenner", n_electrodes=48, dipoles=[size])
   ...     field = measure(plan).to_frame()
   ...     station = (field["a"] + field["b"]) / 2
   ...     rho = field["resistivity"]
   ...     line = pd.DataFrame({"station": station, "resistivity": rho})
   ...     erp = wx.ResistivityProfiling().fit(line)
   ...     clay = rho[station.between(60, 75)].min()
   ...     rock = rho[station.between(155, 170)].min()
   ...     print(f"AB {15 * size} m: clay {clay:.0f}, fracture {rock:.0f}")
   ...     print(f"   drill at {erp.station_:g} m")
   AB 15 m: clay 115, fracture 190
      drill at 72.5 m
   AB 45 m: clay 224, fracture 345
      drill at 67.5 m
   AB 90 m: clay 640, fracture 570
      drill at 120 m

.. figure:: /images/user_guide/profiling_line.png
   :alt: Profiles with three lengths of AB, and the ERT section of the same line.
   :align: center
   :width: 90%

   Top: the same line with three lengths of AB. Bottom: its ERT section. The two dashed boxes are the clay
   and the fractured zone.

With a short AB, the clay wins, and the borehole would be dry. A longer AB does not repair it. Both lows fade,
because the measurement becomes a mean over a ground much wider than the targets, and the chosen
station is then neither of them.

.. important::

   From AB 15 to 45 m, the two lows weaken by almost the same factor. So a second profile with a longer AB
   does not tell a pocket of clay from a narrow fracture.

The measurement that decides
----------------------------

An :ref:`ERT section <guide-ert>` of the same line separates the depths. Read it under each low:

.. code-block:: pycon

   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=48)
   >>> section = wx.ERT().fit(measure(plan)).section_
   >>> deep = section[section["depth"].between(8, 14)]
   >>> for name, place in {"clay": (60, 75), "fracture": (155, 170)}.items():
   ...     rho = deep.loc[deep["x"].between(*place), "resistivity"].median()
   ...     print(f"under the {name}: {rho:.0f} ohm.m")
   under the clay: 874 ohm.m
   under the fracture: 60 ohm.m

Rock is found under the clay, and the fractured zone goes on. This is a simple ground, and a real section is less clean, but the question
is the same: *does the low continue in depth?* Without an ERT, make a :ref:`sounding <guide-sounding>` on each
low.

The distance between the stations
---------------------------------

To walk faster, some teams measure every 20 m in place of every 10 m. The second line of Gbalo was measured every 10 m. Take
one station out of two, first the even ones and then the odd ones:

.. code-block:: pycon

   >>> line = wx.datasets.load_gbalo(line=2)
   >>> for name, part in {
   ...     "every 10 m": line,
   ...     "every 20 m": line.iloc[::2],
   ...     "every 20 m, shifted": line.iloc[1::2],
   ... }.items():
   ...     erp = wx.ResistivityProfiling().fit(part)
   ...     print(f"{name}: {erp.station_:g} m, {erp.power_:g} m wide")
   every 10 m: 270 m, 40 m wide
   every 20 m: 180 m, 60 m wide
   every 20 m, shifted: 270 m, 60 m wide

One of the two faster surveys drills 90 m away, because the best station fell between two of its own. Nothing in its curve
shows the loss. Keep the stations as close as the zone that you look for is wide, or closer. If time is short, measure every 20 m,
then come back every 5 or 10 m around the two or three lowest values.

.. note::

   One very low value alone, between two normal ones, is often a bad contact of an electrode. Wet the
   ground, push the electrode deeper, and measure this station again before you leave.

.. code-dropdown:: /../scripts/generate_user_guide_profiling_line.py
   :language: python
   :title: View the script of the figure on this page
