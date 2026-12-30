.. _tutorial-ssip-sections:

Resistivity and phase of L22
============================

The measurements are clean, and each has its error. This page finds the ground that explains them, and checks how deep it can be believed.

Inversion
---------

.. code-block:: pycon

   >>> import watex as wx
   >>> ssip = wx.SSIP().fit("L22/*.SRS", topography="L22_ground.csv")  # doctest: +SKIP
   >>> summary = ssip.summary()  # doctest: +SKIP
   >>> summary[["misfit", "phase_misfit", "n_data", "n_doubtful"]]  # doctest: +SKIP
   misfit          5.77
   phase_misfit    2.066
   n_data          2845
   n_doubtful      133

It takes about ten minutes. The misfit of the resistivity is 5.8%, on a line that is 2.3 km long with a hill of 100 m. The misfit of the phase is 2.1 mrad, less than the usual error of
one measurement, 2.8 mrad. So the section explains the data as well as they deserve, and a better fit would explain the noise.

.. code-block:: pycon

   >>> wx.set_options(section_colors="jet")  # doctest: +SKIP
   >>> ssip.plot(["section", "phase"])  # doctest: +SKIP

.. figure:: /images/tutorials/ssip/sections.png
   :alt: Resistivity and phase sections of L22, with the topography.
   :align: center
   :width: 95%

   Resistivity (top) and minus the phase (bottom) of L22. South is on the left. Red is high in both: resistive, or polarized.

The sections of the tutorial have the colors ``jet``, in the same direction as the paper. Without the first line, WATex takes the colors of Res2dinv. With ``"jet_r"``, the conductors are red.

Resistivity
-----------

- **From 0 to 700 m, the first 50 m** have less than 100 ohm.m. This is weathered rock and the sediments of the valley.
- **Under it**, the rock has 300 to 3000 ohm.m, with no clear layers. The paper explains why: the intrusion broke the sediments into blocks.
- **Near 1500 m**, the hill is resistive up to the surface: the fresh rock comes out.
- **From 2000 m to the end**, there is a conductor of less than 100 ohm.m, from the surface down. This is probably a fault zone or sediments.
- **Under 1800 to 2100 m**, the rock passes 2000 ohm.m, but this is at the limit of what the line sees.

Phase
-----

Two zones pass 35 mrad:

- a **deep zone** from 650 to 1100 m, with its center near 900 m and 400 m deep;
- a **shallow zone** from 1100 to 1350 m, about 70 m deep, with 70 mrad. It is small and strong.

The resistivity does not show them. At the deep zone, the rock has the resistivity of its neighbors. This is why SSIP was chosen for this site: grains of sulfide that do not touch each other polarize the rock, but do not make it conduct.

What the boreholes found
------------------------

.. figure:: /_static/home/place-baohuashan-check.webp
   :alt: Section of the polarization of L22, with two boreholes and their copper in green.
   :align: center
   :width: 85%

   The polarization of L22, drawn by WATex from the data of the paper. Green is the copper that two boreholes found.

With a limit of 1.5 times the background, 63% of the ground beside the copper is polarized, and 27% elsewhere. Two boreholes are few, so this is a good sign and not a proof.
See :ref:`guide-ip-ore` for the calculation.

.. figure:: /_static/home/paper-baohuashan.webp
   :alt: Figure of the paper: the rocks and the bodies of copper and molybdenum ore along three boreholes.
   :align: center
   :width: 85%

   The rocks and the ore along three boreholes. Red is the rich copper ore. Figure 14 of `Kouabena et al., 2026 <https://doi.org/10.1016/j.oregeorev.2026.107690>`__,
   `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`__.

Checks
------

.. code-block:: pycon

   >>> ssip.plot(["misfit", "coverage"])  # doctest: +SKIP

.. figure:: /images/tutorials/ssip/check.png
   :alt: Misfit of each measurement, and coverage of the section.
   :align: center
   :width: 95%

   Top: what the section does not explain. Bottom: how much the measurements see each part of the ground.

Half of the measurements are explained within 3%, and the longest ones within 7%. The bad points are not spread at random. All the measurements of one pair of electrodes, from 2160 to 2200 m,
miss by more than 30%, and a quarter of those of the pair from 360 to 400 m. The next pair, from 400 to 440 m, already gave impossible signs on the
:ref:`page of the signals <tutorial-ssip-signals>`: two bad pairs share the electrode at 400 m, so it is the first thing to check in the field. WATex gives these points little weight, and they hardly change the section.

The coverage falls fast. At 500 m deep, it is some hundreds of times smaller than near the surface. The colors go on, because the section must have a value everywhere, but they mostly repeat what is above.

.. important::

   Three rules to read this section: trust the position along the line first, then the top of a zone. Do not trust its bottom, because the smoothing always makes it longer.

Next: :doc:`paper`.
