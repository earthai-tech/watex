.. _guide-survey-design:

Survey planning and simulation
==============================

A day in the field costs more than an hour of calculation. If you have an idea of
the target, simulate the survey first: draw the ground, measure it with the
computer, and see if the target comes back. The example is a fracture zone 10 m
wide, under 3 m of rock, and the question is which array to use with 32
electrodes.

:func:`~watex.make_survey` lists the measurements of an array:

.. code-block:: pycon

   >>> import watex as wx
   >>> plans = {
   ...     "wenner": wx.make_survey(
   ...         "wenner", n_electrodes=32, dipoles=range(1, 10)
   ...     ),
   ...     "dipole_dipole": wx.make_survey(
   ...         "dipole_dipole", n_electrodes=32
   ...     ),
   ... }
   >>> plans
   {'wenner': ElectricalSurvey(153 measurements, 32 electrodes from 0 to 155 m), 'dipole_dipole': ElectricalSurvey(378 measurements, 32 electrodes from 0 to 155 m)}

The electrodes are 5 m apart. ``dipoles`` are the lengths of MN, in number of
spacings. For Wenner, they set the depth. Now draw the ground on a
:class:`~watex.Mesh2D`, simulate and invert:

.. code-block:: pycon

   >>> for name, plan in plans.items():
   ...     mesh = wx.Mesh2D.from_survey(plan)
   ...     rho = mesh.fill(800)
   ...     rho[mesh.box(x=(75, 85), depth=(3, 40))] = 60
   ...     line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
   ...     section = wx.ERT().fit(line).section_
   ...     zone = section["x"].between(75, 85)
   ...     zone &= section["depth"].between(5, 12)
   ...     print(name, round(section[zone]["resistivity"].median()))
   wenner 144
   dipole_dipole 76

.. figure:: /images/user_guide/survey_design_two_arrays.png
   :alt: The ground, and the sections found with the Wenner and dipole-dipole arrays.
   :align: center
   :width: 95%

   A zone of 60 ohm.m in a rock of 800 ohm.m, seen with two arrays.

Both arrays find the zone. The dipole-dipole array comes nearer to its true
resistivity and draws its sides better, because it is sensitive to vertical
limits. Its signal is much weaker, however, and the example gives the same error
to both. On a place with strong electrical noise, simulate it with a larger one,
``simulate(plan, noise=0.1)``, before you decide.

The same objects simulate :ref:`IP <guide-ip>`, with ``chargeability`` or
``phase``, and :ref:`SIP <guide-sip>`, with :class:`~watex.SpectralGround2D`.
Change the depth and the width of the target until you lose it: this is the
limit of your survey, and it is worth writing in the report. :ref:`guide-survey-limits` does
it step by step.

Comparison of the arrays
------------------------

:ref:`guide-line-design` does this comparison for you, with the noise and the time of your instrument. Here is how it works, step by step.

:func:`~watex.make_survey` knows eight arrays, described in :ref:`arrays`. Compare what five of them cost and what they see, on a quiet place and on a noisy one:

.. code-block:: pycon

   >>> import pandas as pd
   >>> def study(plan, noise):
   ...     mesh = wx.Mesh2D.from_survey(plan)
   ...     rho = mesh.fill(800)
   ...     rho[mesh.box(x=(75, 85), depth=(3, 40))] = 60
   ...     line = wx.Ground2D(mesh, rho).simulate(plan, noise=noise, random_state=0)
   ...     section = wx.ERT().fit(line).section_
   ...     zone = section["x"].between(75, 85) & section["depth"].between(5, 12)
   ...     signal = line.to_frame()["resistance"].abs().min()
   ...     return round(section[zone]["resistivity"].median()), signal
   >>> rows = {}
   >>> for array in ("wenner", "schlumberger", "dipole_dipole", "pole_dipole", "pole_pole"):
   ...     lengths = range(1, 10) if array == "wenner" else (1, 2, 3)
   ...     plan = wx.make_survey(array, n_electrodes=32, dipoles=lengths)
   ...     quiet, signal = study(plan, noise=0.03)
   ...     noisy, _ = study(plan, noise=0.1)
   ...     rows[array] = [len(plan.to_frame()), 100 * signal, quiet, noisy]
   >>> names = ["measurements", "weakest (mV)", "zone, 3 %", "zone, 10 %"]
   >>> pd.DataFrame(rows, index=names).T.round(1)
                  measurements  weakest (mV)  zone, 3 %  zone, 10 %
   wenner                153.0         227.1      144.0       360.0
   schlumberger          296.0          20.9      117.0       239.0
   dipole_dipole         378.0           2.2       76.0       102.0
   pole_dipole           414.0          11.4       82.0       103.0
   pole_pole             171.0         262.6      142.0       193.0

.. figure:: /images/user_guide/survey_design_arrays.png
   :alt: The resistivity found in the zone with five arrays, and their weakest signal.
   :align: center
   :width: 95%

   Left: the resistivity that each array gives to the zone, whose true value is 60 ohm.m. Right: the weakest voltage of the
   survey, for a current of 100 mA.

Read the table in two ways. With the same error for all, the dipole-dipole and the pole-dipole arrays are the best. But look at the weakest voltage, here for a
current of 100 mA: that of the dipole-dipole array is many times smaller than that of Wenner. On a noisy place its error is not the same, it is
much larger. A fair comparison gives each array the error that your instrument would have.

The pole arrays need an electrode far away, ten times the length of the largest distance between electrodes. In a village this is
often the reason to refuse them.

Electrode spacing
-----------------

The line always covers 155 to 160 m. Only the spacing changes:

.. code-block:: pycon

   >>> for spacing, count in ((2.5, 63), (5, 32), (10, 17)):
   ...     plan = wx.make_survey(n_electrodes=count, spacing=spacing)
   ...     found, _ = study(plan, noise=0.03)
   ...     deepest = plan.pseudo_position()["depth"].max()
   ...     print(f"{spacing:4} m: {len(plan.to_frame())} measurements, down to {deepest:.0f} m, zone {found}")
    2.5 m: 936 measurements, down to 13 m, zone 69
      5 m: 378 measurements, down to 26 m, zone 76
     10 m: 120 measurements, down to 35 m, zone 80

With twice the electrodes, there are more than twice the measurements, but the depth is divided by two: the separations are counted in
spacings. A spacing equal to the width of the target, 10 m here, is the largest that still finds it, and it draws it with two or three
blocks. Half of the width of the target is a good rule.

Duration of the measurements
----------------------------

An instrument needs a time for each current dipole, and measures several potentials during it. Count the current dipoles, not the
measurements:

.. code-block:: pycon

   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32)
   >>> table = plan.to_frame()
   >>> injections = len(table[["a", "b"]].drop_duplicates())
   >>> print(f"{len(table)} measurements, {injections} injections, {injections * 8 / 60:.0f} min at 8 s each")
   378 measurements, 78 injections, 10 min at 8 s each

Each of these dipoles is used several times if the instrument has fewer channels than potentials. Write the list for the instrument
with ``table.to_csv("sequence.csv")``, and change its columns to the format of your instrument.

Grounds of any shape
--------------------

``box`` cuts rectangles, and any calculation on ``mesh.centers`` gives another shape. Here is a rock that goes down along the line, with a round
cavity:

.. code-block:: pycon

   >>> import numpy as np
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> place = mesh.centers
   >>> rock = place["depth"] > 5 + 0.06 * place["x"]
   >>> cavity = np.hypot(place["x"] - 50, place["depth"] - 6) < 2.5
   >>> rho = np.select([cavity, rock], [20, 1500], default=100)
   >>> ground = wx.Ground2D(mesh, rho)
   >>> ax = mesh.plot(rho, levels=[30, 60, 150, 400, 1000])

.. figure:: /images/user_guide/survey_design_slope.png
   :alt: A rock that goes down with a cavity, and the section that ERT finds.
   :align: center
   :width: 85%

   Above: the ground. Below: the section. The slope of the rock comes back. The cavity is only a hollow in
   the rock.

This is the most useful simulation of all, before a report: draw what you believe, simulate it with the errors of your line, and compare with the section that
you measured. If they look alike, your drawing is possible. It does not show that it is the only one.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 36 20 44

   * - Function and option
     - Default
     - When to change it
   * - ``make_survey(array)``
     - ``"dipole_dipole"``
     - ``"wenner"``, ``"schlumberger"`` or ``"gradient"`` on a noisy place
   * - ``n_electrodes``, ``spacing``
     - 48 and 5 m
     - Your cable, and half of the width of the target
   * - ``dipoles``
     - 1, 2 and 3
     - Longer ones see deeper with a stronger signal
   * - ``separations``
     - 1 to 6
     - More for the depth, but the signal falls quickly
   * - ``Mesh2D.from_survey(cells=)``
     - 4
     - Cells between two electrodes, more for small objects
   * - ``simulate(noise=)``
     - 0.03
     - The usual error of your place
   * - ``simulate(random_state=)``
     - none
     - A number, to repeat the same errors

Complete script for your data
-----------------------------

This script takes the size, the depth and the resistivity of a target, tries the arrays, and writes a table and the sections:
``python study_design.py --width 10 --top 3 --target 60 --rock 800``. Without options, it uses the zone of this page.

.. code-dropdown:: /../scripts/study_design.py
   :language: python
   :title: View the script: study_design.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   line_design
   survey_design_limits

.. code-dropdown:: /../scripts/generate_user_guide_survey_design.py
   :language: python
   :title: View the script of the figure on this page
