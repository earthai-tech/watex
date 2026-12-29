.. _guide-ip:

Induced polarization (IP)
=========================

A low resistivity is good news only if it comes from water. Clay is as
conductive as many aquifers and gives nothing to a borehole, and salt water is
of no use. The three can have the same resistivity, so the resistivity alone
cannot separate them.

Induced polarization (:term:`IP`) measures one more property. Clay stores
electric charges for a short time and gives them back when the current stops:
this is its :term:`chargeability`. Clean sand, with fresh or salt water, stores
little. The example has two bodies of 30 ohm.m in a ground of 200 ohm.m. The
left one is clay, with 60 mV/V, and the right one is salt water, with the same
5 mV/V as the ground:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey(
   ...     "dipole_dipole", n_electrodes=32, spacing=5
   ... )
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> clay = mesh.box(x=(35, 60), depth=(3, 14))
   >>> salt = mesh.box(x=(95, 120), depth=(3, 14))
   >>> rho, m = mesh.fill(200), mesh.fill(5)
   >>> rho[clay | salt] = 30
   >>> m[clay] = 60
   >>> ground = wx.Ground2D(mesh, rho, chargeability=m)
   >>> line = ground.simulate(plan, random_state=0)
   >>> ip = wx.IP().fit(line)
   >>> print(ip.summary())
   Induced polarization
     misfit         3.13 %
     abs_error      2.75 %
     ip_misfit      0.5501
     n_data         378
     n_doubtful     8
     n_ip_doubtful  6
     n_iter         8

:class:`~watex.IP` finds the resistivity first, then the polarization that
explains the second set of data. A field file needs only one more column than for
ERT, the chargeability (mV/V) or the phase (mrad). :ref:`guide-ip-field` explains
the units and the noise.

.. figure:: /images/user_guide/ip_clay_salt_water.png
   :alt: Two equal conductive bodies, of which only the left one is polarized.
   :align: center
   :width: 95%

   Resistivity, chargeability, and chargeability divided by the resistivity. The
   two bodies look the same in the first view. Only the clay appears in the
   second one.

.. important::

   This rule is for sand, clay and rock. In a landfill, :term:`leachate` is conductive **and** often polarized, because of the waste around it. There, a
   low resistivity with a high chargeability can be leachate, and not clay. Use :ref:`guide-target`, and check with a well.

The last view, the :term:`normalized chargeability`, answers another question.
The chargeability depends on the resistivity as well as on the grains. Divided by
the resistivity, it follows the surface of the grains, and so the amount of
clay. :ref:`guide-ip-clay` shows why this matters. The table gives the numbers:

.. code-block:: pycon

   >>> section = ip.section_
   >>> deep = section["depth"].between(3, 14)
   >>> columns = ["resistivity", "chargeability", "normalized"]
   >>> for name, x in {"clay": (35, 60), "salt": (95, 120)}.items():
   ...     body = section[deep & section["x"].between(*x)]
   ...     print(name, body[columns].median().round(2).tolist())
   clay [41.67, 42.36, 1.01]
   salt [42.6, 5.08, 0.12]

The two resistivities are equal, near 42 ohm.m instead of 30 because the limits
are gradual. The chargeabilities differ by a factor of 8. The clay has 42 mV/V
in the middle of the values instead of 60, for the same reason.

.. note::

   ``ip.plot("all")`` draws the measured and calculated values with the
   sections. The resistivity views keep the names that they have in
   :ref:`ERT <guide-ert>`, and the measured resistivity is
   ``"measured_resistivity"``.

``ip.explore()`` gives intervals for both, as for :ref:`ERT <guide-ert-explore>`. Ask
for the polarization with ``ip.zone(..., value="chargeability")``, and draw it with
``ip.plot(["ip_low", "ip_high"])``. Each polarization is found with its own
resistivity, so its interval holds the error of both.

.. warning::

   Metal polarizes too: pipes, fences and sulphide ore give strong values that
   are not clay. The signal is small, so good contacts matter more than for the
   resistivity. When many measurements are doubtful, look at
   ``ip.plot("ip_misfit")`` before the section.

Units and measured quantities
-----------------------------

In the time domain, the instrument sends a current, stops it, and measures how the voltage dies. The chargeability is the mean
of this small voltage during a window, divided by the voltage before the current stopped:

.. math::
   :label: eq-chargeability

   m_a = \frac{1}{V_0 \, (t_2 - t_1)} \int_{t_1}^{t_2} V(t) \, dt

With :math:`V(t)` in mV and :math:`V_0` in volts, :math:`m_a` is in mV/V. In the frequency domain, the voltage comes late after an
alternating current, and the delay is a phase in mrad. The two speak of the same property, so
:class:`~watex.IP` reads both and says which one it found. Take the same ground, with a phase:

.. code-block:: pycon

   >>> phase = mesh.fill(-4)
   >>> phase[clay] = -40
   >>> twin = wx.Ground2D(mesh, rho, phase=phase)
   >>> other = wx.IP().fit(twin.simulate(plan, random_state=0))
   >>> other.ip_, round(other.ip_misfit_, 2)
   ('phase', 0.48)
   >>> middle = other.section_["depth"].between(3, 14)
   >>> for name, x in {"clay": (35, 60), "salt": (95, 120)}.items():
   ...     body = middle & other.section_["x"].between(*x)
   ...     print(name, round(other.section_["phase"][body].median(), 1), "mrad")
   clay -23.5 mrad
   salt -4.1 mrad

A phase is negative over a polarized ground. The clay stands out as before. Do not compare a chargeability with a phase, or two
chargeabilities measured in different windows: the numbers have other sizes.

Views of a line
---------------

.. code-block:: pycon

   >>> figure = ip.plot("all")
   >>> figure = ip.plot(["ip_misfit", "coverage"])

.. figure:: /images/user_guide/ip_all_views.png
   :alt: The measured and calculated chargeability with the section, the misfit and the coverage.
   :align: center
   :width: 95%

   From top to bottom: measured, calculated, the ground, the differences and the coverage. In the
   measurements, the clay draws an inclined band, because each value depends on two pairs of electrodes. The section
   brings it back to one body.

The differences have the unit of the data, mV/V. They should look like dust, without a shape. A shape that follows one electrode
is a bad contact. A shape around the target means that the section is too smooth: try ``style="blocky"``.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Name
     - What it shows
   * - ``"ip"``
     - The chargeability or the phase of the ground
   * - ``"measured"``, ``"calculated"``
     - Its apparent values
   * - ``"normalized"``
     - The polarization divided by the resistivity
   * - ``"ip_misfit"``
     - The differences, for each measurement
   * - ``"ip_low"``, ``"ip_median"``, ``"ip_high"``
     - The likely values, after ``explore``
   * - ``"section"``, ``"measured_resistivity"``, ``"calculated_resistivity"``, ``"misfit"``, ``"coverage"``
     - The resistivity, as in :ref:`ERT <guide-ert>`

Several lines in 3D
-------------------

With two lines or more, :class:`~watex.View3D` puts their sections at their places on the map, and saves a web page that turns with the mouse:

.. code-block:: python

   lines = {"L1": (first, [(0, 0), (310, 0)]), "L2": (second, [(0, 60), (310, 60)])}
   wx.View3D(lines, name="chargeability").save("lines.html")

:ref:`guide-view3d` explains the options, and :ref:`example-parallel` follows a polarized zone from line to line.

Clay, water and rock on one figure
----------------------------------

Draw each block with its two values, and the ground separates by itself:

.. figure:: /images/user_guide/ip_crossplot.png
   :alt: Chargeability against resistivity, one point for each block, and the section with three classes.
   :align: center
   :width: 95%

   Left: one point for each block that the data see. Right: the same three groups on the section. The boxes are the
   true bodies.

Two limits, read on the figure, are enough to name the groups:

.. code-block:: pycon

   >>> import numpy as np
   >>> section = ip.section_
   >>> seen = section["coverage"] > 0.02
   >>> low = section["resistivity"] < 80
   >>> polarized = section["chargeability"] > 20
   >>> section["ground"] = np.select(
   ...     [low & polarized, low], ["clay", "salt water"], "rock"
   ... )
   >>> groups = section[seen].groupby("ground")
   >>> groups[["resistivity", "chargeability"]].median().round(0)
               resistivity  chargeability
   ground
   clay               41.0           42.0
   rock              196.0            5.0
   salt water         42.0            5.0
   >>> print(groups["x"].agg(["min", "max"]).round(0).drop("rock"))
                min    max
   ground
   clay        36.0   59.0
   salt water  59.0  119.0

The limits of the two bodies, 35 to 60 m and 95 to 120 m, are found within a block. One block at the edge of the clay, at 59 m, takes the name of the salt water. The points between the groups are the borders of the
bodies, where the smoothing mixes them with the rock. These limits, 80 ohm.m and 20 mV/V, belong to this line only. Read
yours on your own figure, or from a borehole.

Uncertainty of the polarization
-------------------------------

.. code-block:: pycon

   >>> ip = ip.explore(30, random_state=0)
   >>> for name, x in {"clay": (35, 60), "salt": (95, 120)}.items():
   ...     zone = ip.zone(x=x, depth=(4, 12), value="chargeability")
   ...     print(f"{name}: {zone['low']:.0f} to {zone['high']:.0f} mV/V")
   clay: 48 to 60 mV/V
   salt: 5 to 6 mV/V
   >>> axes = ip.plot(["ip_low", "ip_high"])

.. figure:: /images/user_guide/ip_intervals.png
   :alt: The low and the high ends of the chargeability.
   :align: center
   :width: 95%

   The low end and the high end of the chargeability. The clay is in both. The salt water is in neither.

The intervals of the two bodies are far from each other, so the answer does not depend on the choice of one section. On a real line,
if the intervals of two zones touch, say that they cannot be separated.

The resistivity says where the current goes, and it is not sure either. So each row of ``ip.ip_sections_`` is found with the resistivity of the same row of
``ip.sections_``, and the two rows together are one possible ground. To ask for a place that is conductive **and** polarized, count the rows where both are true:

.. code-block:: pycon

   >>> both = (ip.sections_ < 80) & (ip.ip_sections_ > 20)
   >>> chance = both.mean(axis=0)
   >>> place = ip.section_["depth"].between(5, 11)
   >>> for name, x in {"clay": (40, 55), "salt": (100, 115)}.items():
   ...     inside = place & ip.section_["x"].between(*x)
   ...     print(f"{name}: {chance[inside].mean():.0%}")
   clay: 99%
   salt: 0%

:class:`~watex.TargetSection` does it for you: see :ref:`guide-target-chance`.

Error of the measurements
-------------------------

``ip_error`` says how much difference to accept, in the unit of the data. By default it is a tenth of the middle value of the line. Try
other values:

.. code-block:: pycon

   >>> for error in (0.2, 0.5, 3):
   ...     test = wx.IP(ip_error=error).fit(line)
   ...     values = test.section_["chargeability"]
   ...     print(f"{error} mV/V: {values.min():.0f} to {values.max():.0f}")
   0.2 mV/V: 1 to 133
   0.5 mV/V: 2 to 107
   3 mV/V: 5 to 74

The largest true value is 60 mV/V. With 0.2, the section follows the noise and one block goes above 130. With 3, it is
quieter, and the clay is still there. In each case, one block alone can be far too high: report the mean of a zone,
as above, and never the highest block. If you measured some points twice, the usual difference between the two is
the right number.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 18 22 60

   * - Option
     - Default
     - When to change it
   * - ``ip_error``
     - a tenth of the middle value
     - You know the difference between repeated measurements
   * - ``style``
     - ``"smooth"``
     - ``"blocky"`` for a lens of clay with sharp limits
   * - ``settings``
     - none
     - Smoothing, style and limits of the polarization alone, or a known body: see :ref:`guide-ip-ore`
   * - ``error``, ``robust``, ``flatness``, ``depth``, ``max_iter``
     - as in ERT
     - See :ref:`the options of ERT <guide-ert-settings>`

Complete script for your data
-----------------------------

This script reads a file, draws every view, names the blocks with two limits that you choose, and writes a table:
``python study_ip.py my_line.dat --rho 80 --ip 20``. Without a file, it uses the line of this page.

.. code-dropdown:: /../scripts/study_ip.py
   :language: python
   :title: View the script: study_ip.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   ip_field_data
   ip_clay_or_rock
   ip_ore

.. code-dropdown:: /../scripts/generate_user_guide_ip.py
   :language: python
   :title: View the script of the figures on this page
