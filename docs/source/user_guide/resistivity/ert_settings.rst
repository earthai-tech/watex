.. _guide-ert-settings:

ERT: Settings of the inversion
==============================

The options of :class:`~watex.ERT` do not change the data. They say which section to keep
among all those that explain them. A structure that stays when you change them comes from
the measurements. A structure that comes and goes is a choice of the program. This page
turns that idea into a test.

Four settings on one line
-------------------------

The ground is again the fracture zone of :ref:`guide-ert`: 60 ohm.m from 70 to 85 m, in a
rock of 600 ohm.m, under 4 m at 120 ohm.m.

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(600)
   >>> rho[mesh.box(depth=(0, 4))] = 120
   >>> rho[mesh.box(x=(70, 85), depth=(4, 40))] = 60
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
   >>> settings = {
   ...     "smooth": {},
   ...     "blocky": {"style": "blocky"},
   ...     "vertical": {"flatness": 0.3},
   ...     "horizontal": {"flatness": 3},
   ... }
   >>> sections = {
   ...     name: wx.ERT(**options).fit(line)
   ...     for name, options in settings.items()
   ... }

Compare what each one says about the zone and the rock, between 5 and 12 m:

.. code-block:: pycon

   >>> def median(ert, left, right):
   ...     table = ert.section_
   ...     part = table["x"].between(left, right)
   ...     part &= table["depth"].between(5, 12)
   ...     return table[part]["resistivity"].median()
   >>> for name, ert in sections.items():
   ...     zone, rock = median(ert, 70, 85), median(ert, 20, 50)
   ...     misfit = f"misfit {ert.misfit_:.1f} %"
   ...     print(f"{name:10} zone {zone:.0f}, rock {rock:.0f}, {misfit}")
   smooth     zone 68, rock 490, misfit 3.0 %
   blocky     zone 63, rock 588, misfit 3.0 %
   vertical   zone 64, rock 451, misfit 3.0 %
   horizontal zone 72, rock 576, misfit 2.9 %

.. figure:: /images/user_guide/ert_four_settings.png
   :alt: Four sections of the same line with the same colors.
   :align: center
   :width: 95%

   One line and four settings, with the same colors. The zone is in all of them, at the
   same place.

All four explain the data equally well, at 3 percent. The zone is always there, at 63 to
72 ohm.m, so it is real. The rock is less sure: it changes by a third from one section to
the other. Write a range in the report, and not the number of the section that you
prefer.

Look at the bottom too. With ``flatness=0.3`` the zone goes on below 20 m, and with
``flatness=3`` it fades. The data do not decide how deep it goes.

Choice of the settings
----------------------

- ``style``: keep ``"smooth"`` for a ground that changes slowly, such as a weathered layer
  that becomes rock. Use ``"blocky"`` when the geology has sharp limits, such as a dike or
  a fault. Here the ground was made of blocks, and ``"blocky"`` comes nearest to the truth.
  ``"sharp"`` goes further, for a strong rock at depth: see :ref:`guide-ert-strong-rock`.
- ``flatness``: 1 has no preference. Use 2 or 3 for sediments, and 0.3 or 0.5 to look for a
  vertical fracture. Say so in the report, because it favors what you look for.
- ``depth``: the default is 1.5 times the deepest measurement. A deeper section does not see
  deeper. Its bottom only repeats what is above.

Colors deserve the same care. Two sections with their own scales look different even when
they agree. Give the same ``levels`` to both:

.. code-block:: pycon

   >>> levels = [50, 75, 100, 150, 200, 300, 400, 600]
   >>> ax = sections["smooth"].plot(levels=levels, title="Smooth")
   >>> ax = sections["blocky"].plot(levels=levels, title="Blocky")

Error of the measurements
-------------------------

``error`` has more effect than all the others, because it says when to stop. Tell WATex that
the same line has an error of 10 percent:

.. code-block:: pycon

   >>> careful = wx.ERT(error=0.1).fit(line)
   >>> print(f"misfit {careful.misfit_:.0f} %")
   misfit 9 %
   >>> print(f"rock {median(careful, 20, 50):.0f} ohm.m")
   rock 353 ohm.m

The section stops at 9 percent, and the rock falls from almost 500 to about 350 ohm.m. A
part of the signal was taken for noise. In the other direction, a section that believes noisy
data too much fills with small spots. When the file gives an error for each
measurement, WATex uses it where it is larger than ``error``.

To know the real error, measure some points twice by exchanging AB and MN. The two
resistances should be equal, and their usual difference, as a part of the value, is a
careful choice for ``error``. If you do not know it, ``error="auto"`` finds it from the line.

.. important::

   A test of the settings cannot find everything. All the sections suppose that the ground
   is the same on both sides of the line. Cross the line with a second one at the place where
   you want to drill, or compare it with a :ref:`sounding <guide-sounding>`.

:ref:`guide-ert-blocks` has the finer settings: the size of the blocks, the known zones, the borders and the limits of
the resistivity.

:meth:`~watex.ERT.explore` goes further and gives an interval to each zone
(:ref:`guide-ert-explore`). :ref:`theory-inversion` explains what each option does in the
equations.

.. code-dropdown:: /../scripts/generate_user_guide_ert_settings.py
   :language: python
   :title: View the script of the figure on this page
