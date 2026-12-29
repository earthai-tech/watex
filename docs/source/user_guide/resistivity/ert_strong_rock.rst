.. _guide-ert-strong-rock:

ERT: Find a strong rock at depth
================================

In many places, a weathered layer lies between a hard cover and the fresh rock. With the usual settings, the rock often comes
out weak, and its top is not clear. Two options of :class:`~watex.ERT` change this, without any borehole:

.. code-block:: python

   ert = wx.ERT(style="sharp", error="auto").fit(line)

.. figure:: /images/user_guide/ert_strong_rock.png
   :alt: Three sections of one line. The rock is weak at the top, stronger in the middle, and has a clear limit at the bottom.
   :align: center
   :width: 100%

   Simulated line: 8 m of laterite at 1,500 ohm.m, a weathered layer at 150 ohm.m, and granite of 4,000 ohm.m under the dashed line. The
   measurements have an error of 1 percent.

Let WATex find the error
------------------------

``error`` says how close the section must come to the measurements. The rock at depth changes them by a few percent only. If
``error`` is larger than the real error, the section stops too early, and the rock is the first thing lost.

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey(
   ...     "schlumberger", n_electrodes=30, separations=range(1, 10)
   ... )
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> rho = mesh.fill(4000)
   >>> rho[mesh.box(depth=(0, 16))] = 150
   >>> rho[mesh.box(depth=(0, 4))] = 1500
   >>> ground = wx.Ground2D(mesh, rho)
   >>> line = ground.simulate(plan, noise=0.01, random_state=0)

   >>> usual = wx.ERT().fit(line)
   >>> sharp = wx.ERT(style="sharp", error="auto").fit(line)
   >>> print(f"{usual.error_:.0f} % and {sharp.error_:.0f} %")
   3 % and 1 %

With ``"auto"``, WATex begins from 1 percent. It chooses the smoothing for which the section best predicts measurements that were
left out, so noisy measurements still give a simple section. ``error_`` is what it found.

Just under the true top of the rock:

.. code-block:: pycon

   >>> def rock(ert):
   ...     table = ert.section_
   ...     part = table["x"].between(45, 100)
   ...     part &= table["depth"].between(19, 24)
   ...     return table[part]["resistivity"].median()
   >>> print(f"{round(rock(usual), -2):.0f} ohm.m")
   900 ohm.m
   >>> bool(rock(sharp) > 1.8 * rock(usual))
   True

Choose the sharp style
----------------------

``"smooth"`` and ``"blocky"`` make a strong contrast cost more than a weak one, so the rock comes out weaker than it is. In
``"sharp"``, only the number and the length of the limits count. The inversion begins smooth, and its changes come together little by
little.

Does it invent a strong rock? Here is the same ground with a weathered rock of 600 ohm.m:

.. figure:: /images/user_guide/ert_weak_rock.png
   :alt: Three sections of the line with a weathered rock. None of them has a strong rock.
   :align: center
   :width: 100%

   The same three settings when the rock is weathered. None of them draws fresh granite.

We made 21 other simulated lines that were not used to choose the method, with and without a strong rock, with steps and with fractures. Each number is
a mean:

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - Settings
     - Error of the section
     - Rock found, as a part of the true value
     - Deep ground where a strong rock was invented
   * - ``error=0.05``
     - 0.32
     - 0.24
     - less than 1 %
   * - Usual settings
     - 0.30
     - 0.27
     - less than 1 %
   * - ``error="auto"``
     - 0.23
     - 0.46
     - less than 1 %
   * - ``style="sharp", error="auto"``
     - 0.17
     - 0.75
     - less than 1 %

The error of the section is the mean difference of the logarithms: 0.30 is a factor of 2. These numbers are for measurements with an
error of 1 percent. At 3 percent, the four rocks are 0.25, 0.36, 0.38 and 0.55 of the true one.

Compare settings on your own line
---------------------------------

A small misfit does not prove that a section is right. :meth:`~watex.ERT.hide_measurements` does a harder test: it hides a part of the
measurements, inverts the others, and predicts the hidden ones.

.. code-block:: pycon

   >>> for ert in (usual, sharp):
   ...     hidden = ert.hide_measurements(0.1)
   ...     print(f"{hidden['difference'].median():.0f} %")
   3 %
   1 %

Keep the settings with the smallest difference. :ref:`guide-ert-res2dinv` does this on five real lines.

Other controls
--------------

They are in :class:`~watex.SectionSettings`:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Setting
     - Meaning
   * - ``sharpness``
     - From 0 to 1. With 1, a limit costs the same whatever its contrast. Lower it if the section has steps that you do not believe
   * - ``edge``
     - A change below this part, from a block to the next, stays smooth: 0.1 by default
   * - ``cooling``
     - How fast the detail comes. With 2 or 3, a ground with very strong contrasts is safer, and slower
   * - ``bounds``
     - Lowest and highest resistivity, if the rock takes a value that no rock has

``flatness=2`` often helps on layers. It leaves fewer of the small spots near the surface that come from the noise. Spots that stay
are in the measurements.

.. important::

   The top of the rock is better known than its resistivity. In about one test of five, the value was wrong by more
   than a factor of 2, so do not read the quality of the rock from it. A narrow fracture in the rock, under a conductive layer, is
   also mostly hidden. :meth:`~watex.ERT.explore` shows the range of the values, and a borehole can fix the depth
   (:ref:`guide-ert-rock-depth`).

.. code-dropdown:: /../scripts/generate_user_guide_ert_strong_rock.py
   :language: python
   :title: View the script of the figures on this page
