.. _guide-ip-ore:

IP: Find an ore body
====================

Sulfide grains polarize strongly, so :term:`IP` is a usual method to look for ore. The result depends on the type of ore. Scattered
grains, called disseminated ore, are easy to see. A massive ore conducts the current so well that it hides its own polarization.

.. figure:: /images/user_guide/ip_ore.png
   :alt: Four sections. Disseminated ore is found. Massive ore looks weak and too deep, until its limits are known.
   :align: center
   :width: 95%

   Simulated lines, with electrodes every 20 m. The dashed box is the true body, from 30 to 90 m deep. The ore has 60 mV/V in the first
   three sections. The last conductor has 5 mV/V, as the ground around it.

.. list-table::
   :header-rows: 1
   :widths: 52 24 24

   * - Middle value in the box
     - True
     - Found
   * - Disseminated ore, 700 ohm.m
     - 60 mV/V
     - 36 mV/V
   * - Massive ore, 20 ohm.m
     - 60 mV/V
     - 11 mV/V
   * - Massive ore, with its limits from boreholes
     - 60 mV/V
     - 60 mV/V
   * - Conductor without ore, with the same limits
     - 5 mV/V
     - 2.5 mV/V

All four sections explain the measurements equally well, within 0.7 mV/V. The misfit does not show the problem of the second one. WATex
does: ``print(ip.summary())`` says when the strongest polarization is under a conductor.

Give the limits of a massive ore
--------------------------------

When a borehole crossed the conductor, write its limits and its resistivity in a sharp zone. The polarization stays free, so the line
itself says if the conductor is polarized:

.. code-block:: pycon

   >>> import watex as wx
   >>> plan = wx.make_survey(
   ...     "dipole_dipole", n_electrodes=30, spacing=20, dipoles=(1, 2)
   ... )
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> ore = mesh.box(x=(260, 340), depth=(30, 80))
   >>> rho, m = mesh.fill(1000), mesh.fill(5)
   >>> rho[ore], m[ore] = 20, 60
   >>> ground = wx.Ground2D(mesh, rho, chargeability=m)
   >>> line = ground.simulate(plan, random_state=0)
   >>> body = wx.KnownZone(20, x=(260, 340), depth=(30, 80), sharp=True)
   >>> for zones in ([], [body]):
   ...     ip = wx.IP(settings={"zones": zones}).fit(line)
   ...     table = ip.section_
   ...     inside = table["x"].between(260, 340)
   ...     inside &= table["depth"].between(30, 80)
   ...     found = table["chargeability"][inside].median()
   ...     print(len(zones), "zone:", round(found, -1), "mV/V")
   0 zone: 20.0 mV/V
   1 zone: 60.0 mV/V

The limits do not need to be exact. On the line of the figure, a wrong zone gives these values, for a true one of 60 mV/V:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - Error of the zone
     - Chargeability found in it
   * - 15 m too deep
     - 65 mV/V
   * - 40 m too far along the line
     - 65 mV/V
   * - Half as thick
     - 76 mV/V
   * - 20 m wide instead of 80 m
     - 40 mV/V
   * - 60 ohm.m instead of 20
     - 28 mV/V

In the same way, a conductor without ore stayed near 2.5 mV/V with a zone 15 m too deep or 40 m too far. So the strongest effect comes from
the resistivity: measure it in the borehole or on core samples.

Settings of the polarization alone
----------------------------------

These settings of :class:`~watex.SectionSettings` do not change the resistivity:

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Setting
     - When to use it
   * - ``ip_smoothing``
     - Below 1, a small body becomes stronger. With 0.3, the maximum of the disseminated ore goes from 57 to 75 mV/V, above the true 60.
       The middle value hardly changes
   * - ``ip_style="blocky"``
     - A body with sharp limits. The middle value of the disseminated ore goes from 36 to 41 mV/V. It does not help the massive ore
   * - ``ip_bounds``
     - Lowest and highest value, such as ``(0, 100)``, from core samples. It stops isolated blocks that are too strong
   * - ``polarization`` of a :class:`~watex.KnownZone`
     - The chargeability of a zone, measured on core samples

.. code-block:: pycon

   >>> settings = wx.SectionSettings(ip_style="blocky", ip_bounds=(0, 100))
   >>> ip = wx.IP(settings=settings).fit(line)

They work in the same way for :class:`~watex.SIP` and :class:`~watex.SSIP`, with the size of the phase in mrad.

.. _guide-ip-ore-kinds:

See the kinds of ground
-----------------------

``plot("ore")`` sorts the blocks with their two properties: polarized, conductive, or both. Disseminated ore is only polarized. Massive ore
is polarized and conductive.

.. figure:: /images/tutorials/ssip/ore.png
   :alt: Phase, metal factor and kinds of ground of line L22, with two boreholes. Copper is green.
   :align: center
   :width: 95%

   Line L22 of the copper deposit of Baohuashan, measured with SSIP. The green parts of the boreholes contain copper. The limit of
   the polarized ground is 1.5 times the background here, chosen with these boreholes.

:meth:`~watex.IP.ore_indicators` gives the same kinds in a table, with the metal factor. The metal factor is the polarization divided by the
resistivity, times 1000:

.. code-block:: pycon

   >>> ip = wx.IP(settings={"zones": [body]}).fit(line)
   >>> table = ip.ore_indicators()
   >>> inside = table["x"].between(260, 340)
   >>> inside &= table["depth"].between(30, 80)
   >>> table["kind"][inside].mode()[0]
   'both'

By default, a polarized block has twice the background, and a conductive one a quarter of the middle resistivity. The background is the
middle value of the section. When boreholes are available, set the limits with them:

.. code-block:: pycon

   >>> table = ip.ore_indicators(polarized=20, conductive=100)
   >>> figure = ip.plot("ore")  # with the same limits

On L22, the blocks beside the copper of the two boreholes compare like this with the others, between 50 and 550 m deep:

.. list-table::
   :header-rows: 1
   :widths: 52 24 24

   * -
     - Beside the copper
     - Elsewhere
   * - Polarized, with the usual limit
     - 25%
     - 11%
   * - Polarized, with 1.5 times the background
     - 63%
     - 27%
   * - Middle value of the metal factor
     - 38
     - 41
   * - Middle value of the resistivity
     - 800 ohm.m
     - 540 ohm.m

The copper there is polarized and resistive. The metal factor does not separate it from the rest, so do not use it alone. It is useful for
massive ore. Two boreholes are few, and the ground elsewhere was not drilled: it can hold copper too.

For a chargeability, the table also has ``sulfide_percent``, an estimate of the volume of metal grains from the relation of Revil et al. It
counts pyrite and graphite too, so it is not a grade.

.. paper:: Revil et al. (2022)
   :doi: 10.3390/min12050571

   Revil, A., et al. (2022). Induced polarization as a tool to assess mineral deposits: a review. *Minerals*, **12** (5), 571.

In SBC, write the limits in the settings of the line, under **Kinds of ground, for ore**.

With several parallel lines, find the ore in 3D and place a borehole: see the tutorial :ref:`tutorial-ore`.

.. warning::

   Graphite, barren pyrite, clay and buried metal polarize too. IP shows where to drill, and not the grade of the ore.

.. code-dropdown:: /../scripts/generate_user_guide_ip_ore.py
   :language: python
   :title: View the script of the figure on this page
