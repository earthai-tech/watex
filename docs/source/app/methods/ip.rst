.. _app-ip:

IP lines
========

Clay and water can have the same resistivity, and so can a rock with ore and one without. The induced polarization (IP) helps to tell them
apart. It uses the same electrodes as an ERT line, and SBC inverts both together.

.. figure:: /images/app/ip_line.png
   :alt: SBC with the resistivity, the chargeability and the kinds of ground of a line, and the settings on the right.
   :align: center
   :width: 100%
   :figclass: wx-window

   A line of the tutorial :ref:`tutorial-ore`. The ore, near 290 m, is polarized (orange). The graphite, near 490 m, is
   polarized and conductive (red).

1. Press **Open**. If the file has a chargeability or a phase, SBC chooses the method *Resistivity and IP*.
2. Press **Process** (F7) and clean the data, as explained below. An IP signal is weak, so this matters more than for the resistivity.
3. Press **Topography** if the ground is not flat, then **Invert**.
4. In *Sections to show*, choose what answers your question.

Clean the IP first
------------------

One bad electrode can hide a whole section of the chargeability, while the resistivity stays readable. These steps help most:

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Step
     - What it takes out
   * - Bad electrodes
     - The electrodes whose measurements do not agree with their neighbors
   * - Spikes of the polarization
     - The chargeabilities far from the others around them
   * - Irregular decay curves
     - The irregular curves, from a poor contact or from noise
   * - Chargeability from chosen windows
     - The first milliseconds, where the coupling between the cables is the strongest

The last two appear only if the file has the whole :ref:`decay curves <guide-processing-decays>`, as the ``.bin`` file of a Syscal. The
figure *Decay curves* of the :ref:`statistics <app-statistics>` shows them. :ref:`app-processing-steps` lists all the steps.

Section that answers the question
---------------------------------

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - Your question
     - Section
     - What to look for
   * - Is this conductive zone clay or water?
     - *Polarization of the ground*
     - Clay is polarized. Clean sand with fresh water is not
   * - In a landfill, is this conductive zone leachate?
     - *Resistivity* and *Polarization of the ground* together
     - Leachate is often conductive and polarized. A clay as polarized as it looks the same: check with a well
   * - The rock has a high chargeability everywhere. Is it clay?
     - *Normalized polarization*
     - It is low in a resistive rock without clay
   * - Where can the ore be?
     - *Kinds of ground, for ore*
     - *Polarized* for scattered grains, *Conductive and polarized* for massive ore or graphite
   * - Is the conductor a massive ore?
     - *Metal factor*, beside the two others
     - It is high on every conductor, and low on a resistive ore
   * - Can I believe it?
     - *Measured* and *Calculated polarization*, *What the measurements see*
     - Both polarizations look the same, and the zone is where the measurements see well

:ref:`tutorial-ip-water` uses the first two on a line with clay and an aquifer. :ref:`app-ore` goes from the last three to a borehole.

Limits of the kinds of ground
-----------------------------

*Kinds of ground, for ore* sorts each block with two limits. The usual ones are twice the middle polarization of the section, and a quarter of its
middle resistivity. Where boreholes met the ore, write your own ones in **Kinds of ground, for ore**, until the kinds agree with the
boreholes. The figure changes at once.

.. sbc-settings:: Kinds of ground, for ore

Settings of the polarization alone
----------------------------------

They are in ``Line > Blocks, known zones and limits`` (F9), and they do not change the resistivity:

- **Smoothing of the IP**: try 0.3 if an ore looks too weak. Small spots are only noise.
- **Style of the IP**: *Blocky, flat zones* suits an ore body or a lens of clay.
- **Limits of the IP**: the lowest and the highest value that the ground can have, for example ``0 100`` from core samples.
- A **known zone** can have an IP too, measured on core samples.

.. warning::

   A massive and very conductive ore looks much weaker than it is. In a simulated example of 60 mV/V, the section shows only 11. SBC says it in the
   :ref:`messages <app-messages>` when the strongest polarization is under a conductor. If a borehole gives the limits and the resistivity
   of the conductor, write them as a *Known zone* with *Sharp*, and the polarization comes back. See :ref:`guide-ip-ore`.

Before you compare two lines
----------------------------

- A chargeability depends on its windows of time. Use the same windows for all the lines, and write them in the report.
- The colors follow the values of each section. **Compare** gives the same colors to all the lines: see :ref:`app-compare`.
- A chargeability in mV/V and a phase in mrad are not the same number. Do not put them on one scale.

The chapter :ref:`guide-ip` explains the method, and :ref:`theory-polarization` where the effect comes from.
