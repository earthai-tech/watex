.. _theory:

Scientific background
=====================

The user guide says what to type. These pages say what is calculated, from which
assumptions, and where the method stops being valid. Each one starts from a
physical question and ends with what it means for your data. The equations carry
the symbols of the publications, and the text gives the name of the option or of
the result in WATex.

Lengths are in metres, resistivities in ohm.m (:math:`\Omega\,\mathrm{m}`),
currents in amperes and potentials in volts, except where a unit of the field is
usual: millivolts for the self-potential, milliradians for a phase, mV/V for a
chargeability.

.. toctree::
   :maxdepth: 2
   :class: wx-outline

   resistivity
   inversion
   polarization
   self_potential
   pumping
   validation

.. _theory-methods:

All the methods
---------------

This table comes from the code itself. It says what each method assumes and which
publication it follows. ``wx.cite("ves.forward", format="bibtex")`` gives the
reference of one of them for your article.

.. method-table::
