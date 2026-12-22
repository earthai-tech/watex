.. _guide-sp-field:

SP: Measurement of a profile
============================

A self-potential survey needs two electrodes, a cable and a voltmeter. It is cheap, and easy to
spoil: the values are small, and every move of the base changes them. This page shows what a
move does, how to repair it, and how far apart the stations can be. All the data are
simulated, so the right answer is known.

Drift of the base electrode
---------------------------

One electrode, the base, stays at one place. The other one walks along the line. When the cable
is too short, the base moves too, and all the next values start from another level. In this
example, the source is at 90 m and 15 m deep, and the base moved at 150 m:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> x = np.arange(0, 301, 5.0)
   >>> noise = np.random.default_rng(3).normal(0, 1.5, x.size)
   >>> true = -45 * (1 + ((x - 90) / 15) ** 2) ** -1.5 + noise
   >>> moved = true + np.where(x >= 150, 25, 0)
   >>> line = pd.DataFrame({"station": x, "potential": moved})
   >>> sp = wx.SelfPotential().fit(line)
   >>> columns = ["x", "depth", "peak"]
   >>> print(sp.sources_[columns].round(0).to_string())
          x  depth  peak
   0   91.0   15.0 -44.0
   1  147.0    5.0  14.0

The first source is right. The second one does not exist: it is the step of 25 mV that the
model tries to explain, and it stands where the base moved.

.. figure:: /images/user_guide/sp_base_moved.png
   :alt: A profile with a step at 150 m and a false source, then the repaired profile.
   :align: center
   :width: 90%

   Top: the step where the base moved, and the false source beside it. Bottom: the two
   parts joined.

The repair is in the field book. Before the base moves, measure the last stations again from the
new base. The difference between the two readings is the step. Here the stations at 140 and
145 m were read twice:

.. code-block:: pycon

   >>> again = np.isin(x, [140, 145])
   >>> second = true[again] + 25 + [0.8, -0.6]
   >>> step = np.mean(second - true[again])
   >>> joined = moved - np.where(x >= 150, step, 0)
   >>> line = pd.DataFrame({"station": x, "potential": joined})
   >>> sp = wx.SelfPotential().fit(line)
   >>> print(sp.sources_[columns].round(0).to_string())
         x  depth  peak
   0  91.0   15.0 -44.0

Only the true source is left. Without the second readings, this step
cannot be told from a real contact in the ground, so WATex does not remove it by itself. A slow
drift is different: :class:`~watex.SelfPotential` finds it and removes it.

Distance between the stations
-----------------------------

A shallow source makes a narrow curve, and stations that are too far apart jump over it. Take
the same line with one station in two, in four, then in six:

.. code-block:: pycon

   >>> for step in (1, 2, 4, 6):
   ...     line = pd.DataFrame({"station": x[::step], "potential": true[::step]})
   ...     found = wx.SelfPotential().fit(line).sources_
   ...     depth = found[["depth", "depth_error"]].round(1).to_numpy().tolist()
   ...     print(f"every {5 * step} m: {depth}")
   every 5 m: [[15.0, 0.6]]
   every 10 m: [[15.4, 0.7]]
   every 20 m: [[20.0, 3.9], [20.0, 39.0]]
   every 30 m: []

Each pair is a depth and its error. Up to 10 m, the source is found at 15 m within about one metre.
With a station every 20 m, the depth is only the spacing, which is the smallest one that the
method allows, and the note of ``fit`` says it. A second source appears too, and it is false.
With one every 30 m, nothing is found. Keep the stations closer than the shallowest source that you look for, and take three or
four of them on each anomaly.

.. important::

   Read each station twice, and write down the time, the wet places, the pipes and the fences.
   A single value of 100 mV is almost always metal or a bad contact. WATex counts such a
   station less and calls it doubtful, but it cannot know what you saw.

With a clean profile, :ref:`guide-sp-resistivity` finds where the water leaves and arrives.

.. code-dropdown:: /../scripts/generate_user_guide_sp_field_line.py
   :language: python
   :title: View the script of the figure on this page
