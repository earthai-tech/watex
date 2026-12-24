.. _app-sip:

SIP lines
=========

Two zones have the same resistivity and the same polarization. Are they the same rock? Spectral
induced polarization (SIP) measures the phase at several frequencies, and the frequency of the
largest phase tells them apart.

Open the line
-------------

Select together the Res2dinv files of the line, one for each frequency. SBC puts them in one line if
they have the same measurements and each file says its frequency. A table with a column
``frequency`` works too. If you get several items instead of one, a file does not have the same
measurements as the others.

.. figure:: /images/app/sip_line.png
   :alt: Sections of the phase and of the relaxation time of a line with two zones.
   :align: center
   :width: 100%
   :figclass: wx-window

   A simulated line, measured at 8 frequencies from 0.05 to 100 Hz. Above: the phase. Below: the relaxation time.

Both zones have the same phase, but not the same relaxation time: about 1 s on the left, 0.03 s on
the right. The grains or the minerals of the left zone are larger.

Spectrum of a place
-------------------

Click with the right button on a section, then choose ``Spectrum``.

.. figure:: /images/app/sip_two_spectra.png
   :alt: The phase against the frequency in the two zones, each with a maximum at another place.
   :align: center
   :width: 100%
   :figclass: wx-window

   The spectra at 35 m and at 80 m. The points come from the section, and the curve is the Cole-Cole model.

The largest phase is near 0.2 Hz at 35 m and near 8 Hz at 80 m. The relaxation times that SBC finds,
1.1 and 0.026 s, are close to the true ones of this simulated ground, 1 and 0.03 s.

Settings and views of SIP
-------------------------

- **Error of the phase**: the smallest error of a phase, in mrad. Increase it if the section of the
  phase shows small spots.
- **Phases of all the frequencies**: below the sections to show. It draws the middle value, which has
  less noise, or one frequency.
- **Relaxation time**, **Chargeability (Cole-Cole)** and **Frequency exponent**: these sections are
  offered only if the data give them, and only in the blocks where they are known.
- **Short or long relaxation**: this section is offered when the band is too narrow for a time, but shows on which side of it the
  time is. Coarse grains of sulfide have a longer time than fine ones. See :ref:`guide-sip-short-long`.
- **Kinds of ground, for ore** and **Metal factor**: as for an :ref:`IP line <app-ip>`, with the phase in place of the
  chargeability. Write *Polarized over* in mrad, without the minus sign.

.. note::

   A relaxation time needs a wide band, usually more than two decades of frequency. With 0.16 to 0.9 Hz, it was known in only 6%
   of 600 simulated spectra, and *short or long* in 46%.

In SBC a polarized ground has a negative phase, and the sections draw *minus phase*, so that a strong
polarization has a warm color. The files of Res2dinv have the opposite sign, and SBC changes it. The
chapter :ref:`guide-sip` explains the method.
