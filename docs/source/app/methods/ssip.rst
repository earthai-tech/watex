.. _app-ssip:

SSIP recordings
===============

SIP repeats the survey at each frequency, which is slow. Spread-spectrum induced polarization (SSIP)
sends all the frequencies in one current. The instrument then writes recordings (``.SRS``), and
SBC goes from these files to the section.

Open the recordings
-------------------

Select **all** the ``.SRS`` files of the line, or drop their folder on the window. They become one line.
Files of another line must be in another folder.

What SBC does
-------------

1. It compares the voltage with the current at each frequency and for each repeat. A repeat with a
   disturbance counts less.
2. It separates the polarization of the ground from the coupling between the cables.
3. It leaves out the measurements with more noise than signal.
4. It inverts the resistivity, then the phase.

.. figure:: /images/app/ssip_line_on_a_hill.png
   :alt: Sections of the resistivity and of the phase under a hill.
   :align: center
   :width: 100%
   :figclass: wx-window

   The simulated line of the examples. The true zone is between 200 and 270 m, from 15 to 60 m deep.

Both sections find the zone at the right place along the line. They draw it with soft limits and
closer to the surface than it is, which is usual with a smooth inversion.

Coupling between the cables
---------------------------

Long cables act on each other. This adds a phase that grows with the frequency, and looks like a
polarized ground. To see its size, show ``Measured phase``, click on it with the right button, and
choose ``Signal of the measurement``.

.. figure:: /images/app/ssip_signal_of_a_measurement.png
   :alt: The measured phase grows with the frequency, far above the phase of the ground.
   :align: center
   :width: 75%
   :figclass: wx-window

   One measurement, with 300 m between the current and the voltage. The dashed line is the ground alone.

At 1 Hz the measured phase is 46 mrad, and only 3 mrad come from the ground. Without the correction,
this measurement would draw a polarized zone that does not exist. Untick **Remove the coupling** to see
this effect on the whole section:

.. figure:: /images/app/ssip_with_and_without_coupling.png
   :alt: The phase with the coupling removed, then with the coupling kept.
   :align: center
   :width: 100%
   :figclass: wx-window

   Above: the coupling is removed. Below: it is kept, and a strong zone appears at the bottom.

The zone at the bottom of the second section is false: the simulated ground has nothing there. The misfit is the
same, 1.2 mrad, so it does not warn you. When you see a polarized zone at the bottom of your own
section, think first of the cables.

Settings of SSIP
----------------

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Setting
     - What to know
   * - Electrode B
     - Leave it empty when B is very far, as in a pole-dipole survey. The position in the files is often
       a default value, so SBC does not use it
   * - Groups of frequencies
     - 4 is usual. More groups give more detail of the spectrum, more noise, and a longer calculation
   * - Remove the coupling
     - Leave it on, except to see its size
   * - Error of the phase
     - 1 mrad is usual. Increase it for noisy ground

Spectrum of a zone
------------------

.. figure:: /images/app/ssip_spectrum_of_a_block.png
   :alt: The phase of one block at four frequencies.
   :align: center
   :width: 70%
   :figclass: wx-window

   A block in the polarized zone, at the four groups of frequencies.

The four values are almost equal. In this ground the polarization changes very little with the
frequency, so SBC gives no relaxation time.

Look for ore
------------

- *Kinds of ground, for ore* sorts the blocks with the phase and the resistivity. On a real line with two boreholes, 63% of the blocks
  beside the copper were polarized, and 27% elsewhere, with a limit set from the boreholes. The usual limit found only 25% of
  them. So change **Polarized over** when you have a borehole: see :ref:`app-ip`.
- *Metal factor* did not help on that line, because its copper is in a resistive rock.
- *Short or long relaxation* appears only if the frequencies say something. The narrow band of a field survey often says
  nothing.

.. warning::

   The coupling grows with the distance between the electrodes. SBC removes most of it, but the
   deepest polarized zones stay the least sure. The page :ref:`guide-ssip-cables` shows the size of
   this effect, and the chapter :ref:`guide-ssip` explains the method.

A line of 3,000 measurements takes about 6 minutes. The tab :ref:`Messages <app-messages>` shows
where the calculation is.
