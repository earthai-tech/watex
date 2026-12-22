.. _guide-survey-limits:

Planning: find the limit of a survey
====================================

Every survey stops seeing somewhere. It is better to know this depth before the field than to
explain a dry borehole after it. This page moves one target down, step by step, until the
survey loses it. All the data are
simulated, so the right answer is known.

Move the target down
--------------------

The target is a zone of 60 ohm.m, 15 m wide, in a rock of 800 ohm.m. A function draws it
under a depth ``top``, measures it, and returns the resistivity of the zone and that of the rock
beside it:

.. code-block:: pycon

   >>> import watex as wx
   >>> def look(plan, top, noise):
   ...     mesh = wx.Mesh2D.from_survey(plan)
   ...     rho = mesh.fill(800)
   ...     rho[mesh.box(x=(70, 85), depth=(top, 40))] = 60
   ...     ground = wx.Ground2D(mesh, rho)
   ...     line = ground.simulate(plan, noise=noise, random_state=0)
   ...     section = wx.ERT(error=noise).fit(line).section_
   ...     deep = section["depth"].between(top, top + 8)
   ...     zone = section["x"].between(70, 85)
   ...     beside = section["x"].between(105, 130)
   ...     rho = section["resistivity"]
   ...     return rho[deep & zone].median(), rho[deep & beside].median()

Try two arrays of the same 32 electrodes, with a usual error of 3 percent:

.. code-block:: pycon

   >>> plans = {
   ...     "Wenner": wx.make_survey(
   ...         "wenner", n_electrodes=32, dipoles=range(1, 11)
   ...     ),
   ...     "dipole-dipole": wx.make_survey("dipole_dipole", n_electrodes=32),
   ... }
   >>> for name, plan in plans.items():
   ...     for top in (3, 8, 13, 18):
   ...         zone, rock = look(plan, top, noise=0.03)
   ...         print(f"{name:13} {top:2} m: {zone:.0f} against {rock:.0f} ohm.m")
   Wenner         3 m: 198 against 758 ohm.m
   Wenner         8 m: 423 against 651 ohm.m
   Wenner        13 m: 636 against 708 ohm.m
   Wenner        18 m: 700 against 732 ohm.m
   dipole-dipole  3 m: 123 against 779 ohm.m
   dipole-dipole  8 m: 178 against 781 ohm.m
   dipole-dipole 13 m: 322 against 852 ohm.m
   dipole-dipole 18 m: 375 against 793 ohm.m

Choose a rule before you look at the numbers, such as "seen if the zone has less than half of the
resistivity of the rock". With it, Wenner sees the target only when it starts at 3 m. The dipole-dipole
array sees it down to 18 m. Its electrodes are the same, and only the order of the measurements
changes.

Put the noise of your place
---------------------------

The dipole-dipole array has the weakest voltages, so it suffers more from the noise. Repeat with an error
of 10 percent:

.. code-block:: pycon

   >>> for top in (3, 8, 13, 18):
   ...     zone, rock = look(plans["dipole-dipole"], top, noise=0.1)
   ...     print(f"{top:2} m: {zone:.0f} against {rock:.0f} ohm.m")
    3 m: 124 against 778 ohm.m
    8 m: 241 against 830 ohm.m
   13 m: 414 against 796 ohm.m
   18 m: 497 against 691 ohm.m

.. figure:: /images/user_guide/survey_limits.png
   :alt: Resistivity of the zone divided by that of the rock, against its depth.
   :align: center
   :width: 85%

   What is left of the contrast when the target goes down. The dashed line is the rule of one half.

The zone fades faster. With the rule of one half, the target is now lost
before 13 m, and not after 18 m. At 18 m, the section still shows a weak zone, but nobody would drill
for it.

What to do with the answer
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - The target is lost
     - Try
   * - Because it is deep
     - More electrodes, or a larger ``spacing``
   * - Because of the noise
     - A stronger current, more repeats, or longer ``dipoles``
   * - Because it is narrow
     - A smaller ``spacing``, or a line that crosses it at a right angle

Change one thing, run ``look`` again, and keep the cheapest plan that sees the target. Then write
the limit in the report: "with 10 percent of noise, a zone 15 m wide is seen if it starts above
10 m". A section without a conductive zone
says nothing about what is deeper.

.. warning::

   The simulation has one target in a uniform rock, and the field never has. Take these limits as the
   best case, and plan for a target that is less deep than them.

.. code-dropdown:: /../scripts/generate_user_guide_survey_design_limits.py
   :language: python
   :title: View the script of the figure on this page
