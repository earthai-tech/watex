.. _guide-refraction:

Seismic refraction, alone and with ERT
======================================

A hammer hits the ground, and the geophones of a line feel the wave arrive. In a hard rock the wave is fast, in a soil it is slow.
:class:`~watex.SRT` finds the velocity of the ground from these first arrivals. :func:`~watex.join_sections` then reads it with the
resistivity of the same line.

Read your first arrivals
------------------------

WATex needs the times that you picked, not the records of the seismograph. A table has one row for each arrival:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Column
     - What it is
   * - ``shot``
     - Distance of the shot along the line (m)
   * - ``geophone``
     - Distance of the geophone (m)
   * - ``time``
     - First arrival, in milliseconds or in seconds
   * - ``shot_depth``, ``error``
     - If you have them: depth of the shot (m), and error of the time

:func:`~watex.read_refraction` reads it from CSV or Excel. It also reads the ``.sgt`` files of pyGIMLi, with their topography.

.. code-block:: python

   line = wx.read_refraction("line.csv", topography="levels.csv")

Find the section
----------------

Without a file, you can try it on a simulated ground: 8 m of soil over a rock.

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_refraction(24, spacing=4)
   >>> mesh = wx.Mesh2D.from_stations(plan.stations, depth=32)
   >>> speed = mesh.fill(500)
   >>> speed[mesh.box(depth=(8, 99))] = 3000
   >>> line = wx.simulate_arrivals(plan, mesh, speed, random_state=0)
   >>> srt = wx.SRT().fit(line)
   >>> bool(srt.misfit_ < 1)
   True
   >>> rock = srt.find_rock()
   >>> bool(7 < rock["depth"].median() < 9)
   True

``misfit_`` is the usual difference between your times and those of the section, in milliseconds. It should be close to the error
of your picks.

.. figure:: /images/user_guide/refraction.png
   :alt: First arrivals of 13 shots with the calculated curves, and the velocity section with the true rock.
   :align: center
   :width: 100%

   A simulated line. ``srt.plot("arrivals")`` draws the times, and ``srt.plot()`` the velocity where there are rays.

- ``style="smooth"`` is for a weathered rock. ``"blocky"`` and ``"sharp"`` are for a clear limit.
- ``error`` is the error of a pick near the shot, 0.5 ms by default. Use 1 or 2 ms for S waves or a noisy place.
- The line sees down to about a third of the longest distance between a shot and a geophone. Put shots beyond the two ends.

.. warning::

   Refraction does not see a slow layer under a fast one, such as sand under a hard crust. The rock is then placed too deep.
   It does not see a thin layer either. ERT can show them.

Join it with ERT
----------------

Clay, water and a fractured rock can have the same resistivity. Their velocities differ.

.. code-block:: pycon

   >>> array = wx.make_survey("dipole_dipole", n_electrodes=32, spacing=3)
   >>> mesh = wx.Mesh2D.from_survey(array)
   >>> rho = mesh.fill(2000)
   >>> rho[mesh.box(depth=(0, 8))] = 60
   >>> field = wx.Ground2D(mesh, rho).simulate(array, random_state=0)
   >>> ert = wx.ERT(style="sharp").fit(field)
   >>> both = wx.join_sections(ert, srt)
   >>> list(both.rock_.columns)
   ['x', 'elevation', 'depth', 'low', 'high', 'refraction', 'ert', 'agree']
   >>> bool(7 < both.rock_["depth"].median() < 9)
   True

The distances of both lines must start at the same place.

.. figure:: /images/user_guide/refraction_and_ert.png
   :alt: The resistivity section of a simulated line, and the kinds of ground with the top of the rock from both methods.
   :align: center
   :width: 100%

   At 95 m, ERT alone shows a hole in the rock. The wave is fast there: it is a rock with water in its fractures, drawn in red.

.. list-table:: What each kind of ground can be
   :header-rows: 1
   :widths: 30 70

   * - Kind
     - Often
   * - loose, conductive
     - Clay, wet soil, soft weathered rock
   * - loose, resistive
     - Dry sand or gravel, laterite that is not hard, a fill
   * - hard, conductive
     - Rock with fractures and water, shale, compact ground under the water level
   * - hard, resistive
     - Fresh rock

The limits between them are ``velocity_`` and ``resistivity_``. Give your own values if you know the rock:
``wx.join_sections(ert, srt, velocity=1800, resistivity=500)``.

The depth of the rock
---------------------

- Where both methods ``agree``, within a factor of 1.3, ``depth`` is between the two.
- Where only one of them finds the rock, it gives the depth, with a wider range.
- Where they do not agree, ``depth`` is missing. They see two different limits, and a borehole must say which one is the rock.

How good is it?
---------------

We simulated 60 grounds with a wavy rock, 3 to 26 m deep. In half of them, a weathered rock lies over the fresh one.

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * -
     - Refraction
     - ERT
     - Both
   * - Places where the rock is found
     - 96 %
     - 62 %
     - 87 %
   * - Usual error, clear rock
     - 7 %
     - 5 %
     - 5 %
   * - Usual error, weathered rock
     - 12 %
     - 24 %
     - 15 %

The range from ``low`` to ``high`` held the true depth in 96 % of the places where both agree, and in 93 % of those where one method is
alone. Over a weathered rock, both methods stop too early: the fresh rock is 11 to 23 % deeper than they say.

The calculation of the times was compared with the exact formula of two layers: the difference is under 0.6 %. On a real line
(Penne, Italy), the velocities of WATex and of pyGIMLi 1.6.1 differ by 5 % (median), and 90 % of the blocks by less than 15 %. No line was compared with boreholes yet.

Inverting both methods together
-------------------------------

Some programs invert the two data sets in one calculation, so that both sections have the same limits. We tried it on four
simulated grounds: the depth of the rock was no better. So WATex inverts each method alone, and reads them together.

A line in the field
-------------------

.. figure:: /images/user_guide/refraction_sterpeto.png
   :alt: Resistivity, velocity and kinds of ground of the line of Sterpeto in Italy.
   :align: center
   :width: 100%

   Sterpeto, central Italy: 30 shots and 1,129 arrivals, explained to 1 ms. Data of Penta de Peppo (2026),
   `Zenodo 25449469 <https://doi.org/10.5281/zenodo.25449469>`_, CC BY 4.0.

The ground gets faster with depth, but its resistivity stays near 13 ohm.m. ERT alone finds no limit under most of the line.
Refraction gives one between 6 and 12 m.

.. code-dropdown:: /../scripts/generate_user_guide_refraction.py
   :language: python
   :title: View the script of the figures on this page

.. code-dropdown:: /../scripts/check_refraction.py
   :language: python
   :title: View the script of the 60 simulated grounds
