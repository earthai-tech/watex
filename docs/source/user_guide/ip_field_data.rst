.. _guide-ip-field:

IP: check the polarization data
===============================

The voltage of the polarization is about a hundred times smaller than the voltage of the
resistivity. The same line can therefore give a good resistivity and a poor
chargeability. This page checks the column, its unit and its noise before the section is
used.

Name the column and its unit
----------------------------

A file needs one column more than for :ref:`ERT <guide-ert-field>`. Instruments write it in
several units:

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - In the file
     - Column of WATex
     - What to do
   * - mV/V
     - ``chargeability``
     - Nothing
   * - ms, the area under the decay
     - ``chargeability``
     - Divide by the length of the window in seconds
   * - Phase of the resistivity, mrad
     - ``phase``
     - Keep it negative for a polarized ground

:func:`~watex.read_ert` makes these changes itself for a Res2dinv file, which says its
unit. A table does not say it, so the change is yours. The line of this page has the clay of
:ref:`guide-ip` between 35 and 60 m, and a column in ms with a window of 0.5 s. The noise
grows where the voltage is weak, as in the field:

.. code-block:: pycon

   >>> import numpy as np
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> clay = mesh.box(x=(35, 60), depth=(3, 14))
   >>> rho, m = mesh.fill(200), mesh.fill(5)
   >>> rho[clay], m[clay] = 30, 60
   >>> ground = wx.Ground2D(mesh, rho, chargeability=m)
   >>> line = ground.simulate(plan, chargeability_noise=0, random_state=0)
   >>> field = line.to_frame()[["a", "b", "m", "n", "resistance"]]
   >>> random = np.random.default_rng(1).normal(size=len(field))
   >>> noise = random * (0.5 + 0.25 / field["resistance"].abs())
   >>> field["M_ms"] = 0.5 * (line.data["chargeability"] + noise)
   >>> field["M"] = field["M_ms"] / 0.5
   >>> ip = wx.IP().fit(field, columns={"M": "chargeability"})
   >>> print(ip.summary())
   Induced polarization
     misfit         3.104 %
     abs_error      3.487 %
     ip_misfit      3.316
     n_data         378
     n_doubtful     19
     n_ip_doubtful  71
     n_iter         6
     (note: 8% of the chargeability values have the sign of a ground without polarization. A few can be real near the surface. Many are noise or coupling between the cables. 19% of the chargeability values do not fit the others. Look at them with plot('ip_misfit').)

The resistivity is good, with a misfit of 3 percent. The polarization is less so, and
the two notes say why: some values have the wrong sign, and one in five does not fit. They are explained below.

A wrong sign is the other common mistake. WATex stops when most values have it:

.. code-block:: pycon

   >>> turned = field.assign(M=-field["M"])
   >>> wx.IP().fit(turned, columns={"M": "chargeability"})
   Traceback (most recent call last):
       ...
   watex.exceptions.SurveyError: Most chargeability values have the wrong sign for a polarized ground. Check the sign in the file.

Look at the weak voltages
-------------------------

For the same current, a small resistance is a small voltage. Count the doubtful values in
four groups of the same size, from the weakest to the strongest voltage:

.. code-block:: pycon

   >>> import pandas as pd
   >>> size = ip.survey_.data["resistance"].abs()
   >>> group = pd.qcut(size, 4, labels=["weakest", "weak", "good", "best"])
   >>> doubtful = pd.Series(ip.ip_weight_ < 0.5)
   >>> print(doubtful.groupby(group, observed=True).mean().round(2).to_string())
   resistance
   weakest    0.52
   weak       0.20
   good       0.00
   best       0.03

The doubtful values are among the weak voltages. This is noise, and not a structure. If they
were in all the groups, or around one electrode, the cause would be a bad contact:
:ref:`guide-ert-field` shows how to find it.

.. figure:: /images/user_guide/ip_noise.png
   :alt: Misfit of the chargeability, then the section with two values of ip_error.
   :align: center
   :width: 95%

   Top: the largest differences are at the bottom, where the voltage is weak. Middle: the
   section still shows the clay at its place. Bottom: with ``ip_error=10``, the clay
   becomes a wide stain that starts at the surface.

You do not need to remove these values. ``robust=True``, the default, gives them less weight
and keeps what the good ones say. Remove a value only when you know what is wrong with it.
In the field, a stronger current or a longer stacking repairs the bottom of the section
better than any setting.

How much error to accept
------------------------

``ip_error`` is the usual error, in mV/V or mrad. By default it is a tenth of the middle value
of the line. Compare it with a value that is too large:

.. code-block:: pycon

   >>> def median(ip, left, right):
   ...     table = ip.section_
   ...     part = table["x"].between(left, right)
   ...     part &= table["depth"].between(3, 14)
   ...     return table[part]["chargeability"].median()
   >>> careful = wx.IP(ip_error=10)
   >>> careful = careful.fit(field, columns={"M": "chargeability"})
   >>> for name, result in {"default": ip, "10 mV/V": careful}.items():
   ...     inside, outside = median(result, 35, 60), median(result, 62, 75)
   ...     print(f"{name:8} clay {inside:.0f}, beside it {outside:.0f} mV/V")
   default  clay 37, beside it 5 mV/V
   10 mV/V  clay 37, beside it 14 mV/V

The true values are 60 and 5 mV/V. The noise takes a part of the clay away in both cases.
With 10 mV/V of error, the ground beside the clay rises too, from 5 to 14 mV/V: the section may
ignore most of the signal, so the limits of the clay are lost.

To measure the real error, repeat some points, or exchange AB and MN. Their usual difference is
a good value for ``ip_error``.

.. important::

   Look at the misfit in its own unit. ``ip_misfit_`` is in mV/V or mrad, not in percent. Be
   careful with a zone that stands above the ground by only two or three times this value.

With data that you trust, go to :ref:`guide-ip-clay` to give a name to the zones.

.. code-dropdown:: /../scripts/generate_user_guide_ip_field_data.py
   :language: python
   :title: View the script of the figure on this page
