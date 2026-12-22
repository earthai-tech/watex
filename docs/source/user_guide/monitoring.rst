.. _guide-monitoring:

Follow the ground from one date to the next
===========================================

Water that enters the ground, a leak or salt that moves lowers the resistivity. Measure
the same line again, with the electrodes at the same places, and the difference shows
where. :class:`~watex.TimeLapse` takes the surveys in the order of time.

The change, not two sections
----------------------------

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

The history of a zone
---------------------

``zone`` gives the mean of a zone at each date. ``clear`` is the part of the zone where
the change is more than 5 percent, and more than twice what the errors can give:

.. code-block:: pycon

   >>> lapse.zone(x=(60, 80), depth=(6, 12)).round(0)
          resistivity  change  clear
   date
   March        247.0     0.0    0.0
   May          193.0   -22.0    1.0
   July         162.0   -34.0    1.0

In July the change is -34 percent, close to the true -40. In May it should be 0 at this
depth, and the table says -22: the section is blurred, so a change also spreads under
its true place. Trust where a change is and when it comes more than its lower limit.

A zone that did not change stays at 0:

.. code-block:: pycon

   >>> bool(lapse.zone(x=(110, 130), depth=(6, 12))["change"].abs().max() < 1)
   True

How far to trust it
-------------------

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
   season, or measure the temperature of the ground.

.. code-dropdown:: /../scripts/generate_user_guide_monitoring.py
   :language: python
   :title: View the script of the figure on this page
