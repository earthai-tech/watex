.. _guide-survey-design:

Test a survey before the field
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
   wenner 164
   dipole_dipole 82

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

Go further
----------

.. toctree::
   :maxdepth: 1

   survey_design_limits

.. code-dropdown:: /../scripts/generate_user_guide_survey_design.py
   :language: python
   :title: View the script of the figure on this page
