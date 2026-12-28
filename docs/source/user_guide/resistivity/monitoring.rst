.. _guide-monitoring:

Time-lapse ERT
==============

Water that enters the ground, a leak or salt that moves lowers the resistivity. Measure
the same line again, with the electrodes at the same places, and the difference shows
where. :class:`~watex.TimeLapse` takes the surveys in the order of time.

Change between dates
--------------------

Two sections made separately never agree exactly, even over a ground that did not
change: each one has its own errors. ``TimeLapse`` makes one section, for the first date.
Then it looks for the smallest change that explains how the data moved. The errors that
come back at each date, such as a badly placed electrode, cancel.

Here water enters the ground between 60 and 80 m. It is 6 m deep in May and 12 m deep in
July, and lowers the resistivity by 40 percent:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=5)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> dry = mesh.fill(300)
   >>> dry[mesh.box(depth=(0, 3))] = 100
   >>> lines = {}
   >>> bottoms = {"March": 0, "May": 6, "July": 12}
   >>> for seed, (date, bottom) in enumerate(bottoms.items()):
   ...     ground = dry.copy()
   ...     ground[mesh.box(x=(60, 80), depth=(0, bottom))] *= 0.6
   ...     lines[date] = wx.Ground2D(mesh, ground).simulate(
   ...         plan, noise=0.007, random_state=seed
   ...     )
   >>> lapse = wx.TimeLapse().fit(lines)

With your own files, give their paths: ``{"March": "march.dat", "May": "may.dat"}``.

.. figure:: /images/user_guide/ert_changes.png
   :alt: Two sections of the change. The blue zone between 60 and 80 m is deeper in July.
   :align: center
   :width: 90%

   The change since March, in percent. ``plot(kind="section")`` draws the resistivity
   at each date instead.

History of a zone
-----------------

``zone`` gives the mean of a zone at each date. ``clear`` is the part of the zone where
the change is more than 5 percent, and more than twice what the errors can give:

.. code-block:: pycon

   >>> lapse.zone(x=(60, 80), depth=(6, 12)).round(0)
          resistivity  change  clear
   date
   March        268.0     0.0    0.0
   May          216.0   -19.0    1.0
   July         177.0   -34.0    1.0

In July the change is -34 percent, close to the true -40. In May it should be 0 at this
depth, and the table says -20: the section is blurred, so a change also spreads under
its true place. Trust where a change is and when it comes more than its lower limit.

A zone that did not change stays at 0:

.. code-block:: pycon

   >>> bool(lapse.zone(x=(110, 130), depth=(6, 12))["change"].abs().max() < 1)
   True

Reliability of the changes
--------------------------

We simulated 12 grounds with errors of 3 percent that came back at each date, and others
of 0.7 percent that did not:

- Without any change, no block was marked as clear in the 12 grounds. Two separate ERT
  sections showed false changes of 3 to 18 percent.
- A zone of 20 by 6 m, whose resistivity changed by -50 to +50 percent, was found in 11
  of the 12 grounds. The change was usually too small, about 60 percent of the true one.
  The zone that was missed was deep.

.. warning::

   The resistivity falls by about 2 percent when the ground warms by one degree. Near the
   surface, summer and winter can differ by more than the water does. Compare the same
   season, or give the temperature of the ground: :ref:`guide-monitoring-landfill`.

Comparison with separate sections
---------------------------------

Give each measurement an error of 3 percent that comes back at each date, as an electrode that is a little out of its place does. Then compare
``TimeLapse`` with three separate ERT sections:

.. code-block:: pycon

   >>> import numpy as np
   >>> resistance = {date: one.to_frame()["resistance"] for date, one in lines.items()}
   >>> same = np.exp(np.random.default_rng(5).normal(0, 0.03, len(resistance["March"])))
   >>> field = {
   ...     date: one.with_data(resistance=resistance[date] * same)
   ...     for date, one in lines.items()
   ... }
   >>> together = wx.TimeLapse().fit(field)
   >>> alone = {date: wx.ERT().fit(one).section_ for date, one in field.items()}
   >>> dry_part = ~alone["March"]["x"].between(45, 95)
   >>> for date in ("May", "July"):
   ...     two = 100 * (alone[date]["resistivity"] / alone["March"]["resistivity"] - 1)
   ...     one = together.changes_[date]
   ...     print(f"{date}: false change of {two[dry_part].abs().max():.0f} % alone, {one[dry_part].abs().max():.0f} % together")
   May: false change of 7 % alone, 2 % together
   July: false change of 5 % alone, 2 % together

.. figure:: /images/user_guide/timelapse_together.png
   :alt: The change in July from two separate sections, and from TimeLapse.
   :align: center
   :width: 85%

   The change between March and July. Above: two separate ERT sections. Below: ``TimeLapse``. Water entered
   only between 60 and 80 m.

Outside of the wet zone nothing moved, so every change there is false. The separate sections have false
changes of up to 7 percent, against 2 percent with ``TimeLapse``.

The equation is :eq:`eq-time-lapse`: the unknown is the change, and not the section.

Quality of each date
--------------------

``quality_`` has one row for each date after the first:

.. code-block:: pycon

   >>> lapse.quality_.round(1)
         n_data  n_doubtful  data_change  misfit
   May      378           0         16.3     1.0
   July     378           0         19.1     1.0

``data_change`` is how much the measurements moved, and ``misfit`` how much of it the section leaves. A date whose misfit is as
large as its change says nothing. ``n_doubtful`` counts the measurements that do not fit the others: when it jumps at one date, an electrode was
probably badly planted that day.

Graph of several zones
----------------------

``zone`` gives numbers for each date, so several zones make one figure:

.. code-block:: pycon

   >>> import pandas as pd
   >>> zones = {"0 to 5 m": (0, 5), "6 to 12 m": (6, 12), "14 to 20 m": (14, 20)}
   >>> history = pd.DataFrame(
   ...     {name: lapse.zone(x=(60, 80), depth=depth)["change"] for name, depth in zones.items()}
   ... )
   >>> history.round(0)
          0 to 5 m  6 to 12 m  14 to 20 m
   date
   March       0.0        0.0         0.0
   May       -39.0      -19.0        -3.0
   July      -41.0      -34.0       -13.0
   >>> ax = history.plot(marker="o")

.. figure:: /images/user_guide/timelapse_history.png
   :alt: The change of three depths at each date, with the true one.
   :align: center
   :width: 75%

   The change under 70 m at three depths. The dashed lines are the simulated ground.

The upper zone changes first, and the deeper one follows. The zone at 14 to 20 m never got water. The -13 percent that it shows in July is only the blur of the
method. So write the depth of a front with care: the order of the arrival is safer than the depth.

Choice of the error
-------------------

``change_error`` is the error of a difference between two dates, usually smaller than that of one survey. Look at what it does to the wet zone:

.. code-block:: pycon

   >>> for error in (0.003, 0.01, 0.03):
   ...     other = wx.TimeLapse(change_error=error).fit(lines)
   ...     wet = other.zone(x=(60, 80), depth=(6, 12)).loc["July", "change"]
   ...     misfit = other.quality_.loc["July", "misfit"]
   ...     print(f"{error}: {wet:.0f} % in July, misfit {misfit:.1f} %")
   0.003: -38 % in July, misfit 0.8 %
   0.01: -34 % in July, misfit 1.0 %
   0.03: -29 % in July, misfit 2.8 %

To know the error of your line, measure it twice on the same day, and take the usual difference between the two.

Water content from the change
-----------------------------

A fall of 40 percent is a rise of the water content, of its salt or of its temperature. If the salt and the temperature did not
change, Archie's law, :eq:`eq-archie`, gives the saturation:

.. code-block:: pycon

   >>> change = lapse.zone(x=(60, 80), depth=(6, 12)).loc["July", "change"]
   >>> ratio = (1 + change / 100) ** (-1 / 2)
   >>> print(f"{ratio:.2f} times more water in the pores")
   1.23 times more water in the pores

The exponent 2 is the usual one for a clean rock. With clay, or with a water that became salty, this number is wrong. Take a sample of the
water at each date.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 24 18 58

   * - Option
     - Default
     - When to change it
   * - ``ert``
     - ``ERT()``
     - To choose the first section: ``TimeLapse(ERT(style="blocky"))``
   * - ``change_error``
     - 0.01
     - The difference between two surveys of the same day
   * - ``fit(temperatures=)``
     - none
     - The dates are not in the same season
   * - ``style``
     - ``"blocky"``
     - ``"smooth"`` for a slow drying without limits
   * - ``max_iter``
     - 10
     - WATex says that a date still changed
   * - ``fit(topography=)``
     - none
     - The line is on a slope
   * - ``plot(kind=)``
     - ``"change"``
     - ``"clear"`` for the sure changes only, ``"section"`` for the resistivity
   * - ``plot(dates=)``
     - all
     - To draw one date

Complete script for your data
-----------------------------

This script reads one file for each date, writes the sections of the change and the history of the zones that you name:
``python study_timelapse.py March=march.dat May=may.dat --zone 60,80,6,12``. Without files, it uses the ground of this page.

.. code-dropdown:: /../scripts/study_timelapse.py
   :language: python
   :title: View the script: study_timelapse.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   monitoring_plan
   monitoring_alarms
   monitoring_landfill

.. code-dropdown:: /../scripts/generate_user_guide_monitoring.py
   :language: python
   :title: View the script of the figure on this page
