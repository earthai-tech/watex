.. _guide-processing-lines:

Lines of resistivity and IP
===========================

A line has hundreds of measurements, and nobody looks at each one. Which ones are wrong, and what error do the others
have? Neighbours on the pseudosection see almost the same ground, so a value that is far from them is doubtful. Two
measurements that must be equal say more: their difference is the noise itself. The steps of this page use both.

They work for ERT and IP. The steps that only reject also work for the lines of SIP and SSIP.
:ref:`guide-processing-steps` explains ``apply``, ``undo`` and ``recipe``.

A line with known errors
------------------------

The line is simulated, so the errors are known. The ground has 200 ohm.m, with a clay of 20 ohm.m between 60 and 95 m.
Each measurement is made twice, the second time with AB and MN exchanged. The noise is 2 percent of the value and
0.001 ohm. The electrode at 45 m has a bad contact, 25 values are wrong by a factor of 2.7, and four of them are
negative.

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> plan = wx.make_survey("dipole_dipole", n_electrodes=32)
   >>> mesh = wx.Mesh2D.from_survey(plan)
   >>> clay = mesh.box(x=(60, 95), depth=(3, 14))
   >>> rho, m = mesh.fill(200), mesh.fill(5)
   >>> rho[clay], m[clay] = 20, 50
   >>> ground = wx.Ground2D(mesh, rho, chargeability=m)
   >>> exact = ground.simulate(plan, noise=0, random_state=0).to_frame()
   >>> poles = ["a", "b", "m", "n"]
   >>> one = exact[[*poles, "resistance", "chargeability"]]
   >>> two = one.rename(columns={"a": "m", "b": "n", "m": "a", "n": "b"})
   >>> field = pd.concat([one, two], ignore_index=True)
   >>> random = np.random.default_rng(0)
   >>> factor = 0.02 + 0.001 / field["resistance"].abs()
   >>> factor = 1 + factor * random.normal(size=len(field))
   >>> bad = (field[poles] == 45).any(axis=1)
   >>> factor[bad] *= np.exp(0.6 * random.normal(size=bad.sum()))
   >>> wrong = random.choice(len(field), 25, replace=False)
   >>> factor[wrong] *= np.exp(random.choice([-1, 1], 25))
   >>> factor[wrong[:4]] *= -1
   >>> field["resistance"] *= factor
   >>> work = wx.DataProcessor().fit(field)

Order of the steps
------------------

Go from the largest errors to the smallest ones, because a wrong value also disturbs the judgement of its neighbours:

1. the sign and the places of the electrodes;
2. the negative values, then the bad electrodes, then the spikes;
3. the reciprocals: reject those that disagree, find the error, and average the rest.

.. code-block:: pycon

   >>> for step in (
   ...     "negative",
   ...     "bad_electrodes",
   ...     "line_spikes",
   ...     "reciprocals",
   ...     "reciprocal_errors",
   ...     "average_repeats",
   ... ):
   ...     work = work.apply(step)
   >>> for note in work.history_["note"]:
   ...     print(note)
   4 negative or zero value(s) rejected.
   Electrode(s) at 45 m: 109 value(s) rejected.
   14 spike(s) of 643 values rejected.
   7 of 307 pairs differ by too much: 14 value(s) rejected.
   Error of 2 % and 0.00076 ohm from 300 pairs. The middle error is 3.2 %.
   300 repeat(s) joined. One value has an error of about 3.3 %.

The error that was found, 2 percent and 0.0008 ohm, is close to the true one. The next sections explain each step.

.. figure:: /images/user_guide/processing_line_steps.png
   :alt: Pseudosection before and after the steps, with a cross at each rejected value.
   :align: center
   :width: 95%

   Before: all the values, with colors out of place on two slanted lines that start at 45 m. After: the average of
   the reciprocals. The crosses are the rejected values, most of them on these two lines.

The inversion shows what this changes. Both sections use ``robust=False``, so that each value has the weight of its
error:

.. figure:: /images/user_guide/processing_line_sections.png
   :alt: Two resistivity sections with the clay between 60 and 95 m. The first has false spots near 45 m.
   :align: center
   :width: 95%

   The dashed rectangle is the true clay. Above, the bad electrode makes a resistive spot of more than 500 ohm.m at
   45 m with a conductive one below, which are not in the ground. Below, they are gone, and the misfit falls from 26
   to 6 percent.

The clay itself was found in both cases. By default, :class:`~watex.ERT` also gives less weight to the values that do
not fit (``robust=True``), which hides a part of the errors. The steps are still useful, because you see what was
rejected and why.

Bad electrodes
--------------

A dry or loose electrode spoils all its values, in AB and in MN. ``bad_electrodes`` compares the usual gap between the
values of each electrode and their neighbours with that of the other electrodes. It rejects an electrode when three
conditions are true:

- its gap is more than ``times`` larger (3 by default), and over 10 percent;
- the two electrodes on each side do not have large gaps too;
- the gaps jump from one value to the next.

The last two conditions protect a dike or a fracture, which also gives large gaps, but slow ones and at several
electrodes. For the same reason, two bad electrodes side by side are not found. Name them yourself, from the notes of
the field or the pseudosection:

.. code-block:: pycon

   >>> hand = wx.DataProcessor().fit(field)
   >>> hand = hand.apply("bad_electrodes", places="45, 50")
   >>> hand.history_["note"][0]
   'Electrode(s) at 45, 50 m: 198 value(s) rejected.'

Spikes
------

``line_spikes`` rejects one value that is far from its neighbours. It is a Hampel filter, which compares a value with
a median and counts the distance in robust standard deviations, extended to the pseudosection. The value is compared
with the median of its eight neighbours, with a plane through them, and with the nearest values at the same depth.
Only the smallest of the three gaps counts, so that a limit between two rocks is not a spike.

- ``times`` is the limit, 5 usual gaps. The usual gap is measured on the line and around the value, so a noisy zone
  accepts more. Lower values reject more. A value more than 20 times larger or smaller than its neighbours is always
  rejected, because large errors side by side make their zone look noisy.
- ``least`` keeps every value that is closer than 20 percent to its neighbours.

On simulated lines of five arrays over five grounds, the default rejected less than 2 percent of good values, except
in some short lines over a vertical dike, where it reached 2.6 percent. It found 82 percent of the wrong values on
average, but only a third of them with a gradient array over a strong clay, where good neighbours already differ a
lot. Look at the figure after this step.

.. paper:: Pearson et al. (2016)
   :doi: 10.1186/s13634-016-0383-6

   Pearson, R. K., Neuvo, Y., Astola, J., Gabbouj, M. (2016). Generalized Hampel filters. *EURASIP Journal on Advances
   in Signal Processing*, **2016**, 87.

Weak signal
-----------

Far from the current, the voltage can be smaller than the noise of the ground. The cycles of the instrument often agree
all the same, so its error does not show it. When the file has the voltage, ``weak_signal`` rejects the values under
0.5 mV. Give another ``voltage``, or the smallest ``current`` (mA):

.. code-block:: pycon

   >>> small = exact.assign(voltage=50 * exact["resistance"])
   >>> weak = wx.DataProcessor().fit(small).apply("weak_signal")
   >>> weak.history_["note"][0]
   '37 value(s) with a weak signal.'

If many values are weak, the remedy is in the field: water at the electrodes, and more current.

Reciprocals, repeats and errors
-------------------------------

The resistance does not change when AB and MN are exchanged. The difference between the two values is therefore the
noise, and it is often larger than what the repeated cycles of the instrument say.

``reciprocals`` rejects both values of a pair that differ too much. ``most`` is the limit in percent of their mean.
When it is empty, the limit is 3.5 times the usual difference, and it is larger for a small resistance, which has more
noise.

``reciprocal_errors`` uses the pairs to give an error to all the values. It puts them in groups with a similar
resistance :math:`R` (ohm), and finds the two numbers of

.. math::
   :label: eq-reciprocal-error

   \varepsilon = p + \frac{r}{|R|}

where :math:`\varepsilon` is the error as a part of the value, :math:`p` the part that does not depend on the
resistance, and :math:`r` the smallest error (ohm). It needs 20 pairs. Slater et al. (2000) used this form for
reciprocals, Koestel et al. (2008) made groups of pairs first, and Tso et al. (2017) compare such models.

``average_repeats`` then joins the pairs, and also the values that were measured again with the same electrodes. When
the data have no error yet, the differences give one. Do it last: after it, there are no pairs any more.

Without reciprocals, ``error_model`` writes the same formula with your own numbers:

.. code-block:: pycon

   >>> single = wx.DataProcessor().fit(exact)
   >>> single = single.apply("error_model", percent=2, floor=0.001)
   >>> single.history_["note"][0]
   'The middle error is 3.6 %.'

The inversion fits a value less when its error is larger. It never uses less than its own option ``error``, 3 percent
by default. ``largest_error`` rejects the values over a limit, 10 percent by default.

.. paper:: Slater et al. (2000)
   :doi: 10.1016/S0926-9851(00)00002-1

   Slater, L., Binley, A. M., Daily, W., Johnson, R. (2000). Cross-hole electrical imaging of a controlled saline tracer
   injection. *Journal of Applied Geophysics*, **44**, 85-102.

.. paper:: Koestel et al. (2008)
   :doi: 10.1029/2007WR006755

   Koestel, J., Kemna, A., Javaux, M., Binley, A., Vereecken, H. (2008). Quantitative imaging of solute transport in an
   unsaturated and undisturbed soil monolith with 3-D ERT and TDR. *Water Resources Research*, **44**, W12411.

.. paper:: Tso et al. (2017)
   :doi: 10.1016/j.jappgeo.2017.09.009

   Tso, C.-H. M., Kuras, O., Wilkinson, P. B., Uhlemann, S., Chambers, J. E., Meldrum, P. I., Graham, J., Sherlock, E. F.,
   Binley, A. (2017). Improved characterisation and modelling of measurement errors in electrical resistivity tomography
   (ERT) surveys. *Journal of Applied Geophysics*, **146**, 103-119.

.. _guide-processing-trim:

After a first inversion: a high RMS
-----------------------------------

A few wrong values can make most of a high RMS. Look at ``differences_`` before you change the settings: if the middle
difference is small and the RMS is large, the section is good and some values are not. :meth:`~watex.ERT.trim` leaves out
the values that are far from the section, and inverts the line again. It is the work done with *RMS error statistics* in
RES2DINV. In this line, the clay is deeper, and three values are wrong:

.. code-block:: pycon

   >>> deep = mesh.box(x=(60, 95), depth=(6, 16))
   >>> rho = mesh.fill(300)
   >>> rho[deep] = 30
   >>> line = wx.Ground2D(mesh, rho).simulate(plan, random_state=0)
   >>> line = line.to_frame()[[*poles, "resistance"]]
   >>> line.loc[[20, 60, 130], "resistance"] *= [3, 0.4, 2.5]
   >>> model = wx.ERT().fit(line)
   >>> clean = model.trim()
   >>> clean.left_out_["difference"].round().to_dict()
   {20: 179.0, 43: 11.0, 60: -61.0, 130: 142.0, 172: 10.0}
   >>> before = (model.differences_**2).mean() ** 0.5
   >>> after = (clean.differences_**2).mean() ** 0.5
   >>> print(f"{before:.0f}% before, {after:.0f}% after")
   12% before, 3% after

- The limit is 5 times the middle difference, and at least 10 percent. ``trim(20)`` sets it to 20 percent.
- By default, two neighbours that are far on the same side are kept, because the ground can be the cause. The edge of a
  shallow body, narrower than the blocks, does this. ``keep_neighbors=False`` leaves out these good values too.
  Prefer ``bad_electrodes`` when all of them share one electrode.
- ``left_out_`` is the table of these values. Read it: our simulated good lines lost less than 2 percent. When more than 30 percent
  would go, ``trim`` stops, because the positions or the settings are then the likely cause.

.. warning::

   The RMS always falls after this, so it proves nothing. Compare the two sections. A zone that is in both does not
   depend on the wrong values. A zone that is lost, or that is where many values were left out, must be measured again.

Parts of the line
-----------------

Four steps keep only the measurements that you want:

- ``distance_range`` keeps a part of the line, for all the electrodes or for the middle of the measurement;
- ``depth_range`` keeps a range of pseudo-depth;
- ``geometry`` rejects a large geometric factor, where the voltage is small. When empty, the limit is 5000 times the
  distance between two electrodes;
- ``independent`` rejects the values that are the sum of others. For one current, the voltage from M1 to M3 is the sum
  of M1 to M2 and M2 to M3, so the third value adds nothing.

.. code-block:: pycon

   >>> part = wx.DataProcessor().fit(exact)
   >>> part = part.apply("distance_range", low=40, high=120)
   >>> part = part.apply("depth_range", high=15)
   >>> part.n_data_, part.n_rejected_
   (119, 259)

Places and sign
---------------

Some errors are not noise. They come from the settings of the instrument, or from the cables:

- ``scale_electrodes`` gives the true ``spacing`` when the instrument had another one;
- ``move_electrodes`` moves the line by some metres, or ``only`` the electrodes that were planted elsewhere, for
  example beside a rock;
- ``reverse_line`` starts from the other end, to compare lines measured in opposite directions;
- ``exchange_sign`` corrects M and N that were exchanged. By default it changes only the negative values. Use it when
  you know the cause: a negative value can also be noise, and then it must be rejected.

The voltage and the current were measured, so the resistance stays when an electrode moves, and the apparent
resistivity follows. Here the electrode at 60 m was in fact at 61 m:

.. code-block:: pycon

   >>> moved = wx.DataProcessor().fit(exact)
   >>> moved = moved.apply("move_electrodes", by=1, only="60")
   >>> moved.history_[["changed", "note"]]
      changed                          note
   0       59  1 electrode(s) moved by 1 m.

Only the values of this electrode changed.

Phase and chargeability
-----------------------

The voltage of the polarization is much smaller than the main one, so it has its own errors, and its own steps:

- ``ip_sign`` exchanges the sign if at least three quarters of the values have the wrong one. In WATex, a polarized
  ground has a negative phase and a positive chargeability;
- ``ip_shift`` adds a constant, for example to remove the phase that the instrument gives on a pure resistor;
- ``ip_spikes`` works as ``line_spikes``. ``least`` is in mV/V or mrad;
- ``ip_limits`` rejects what is outside of a range. The limits are positive for a polarized ground, also for the
  phase.

If the file has the whole decay of the voltage, use it first: see :ref:`guide-processing-decays`.

.. code-block:: pycon

   >>> turned = exact.assign(chargeability=-exact["chargeability"])
   >>> turned.loc[[50, 200], "chargeability"] = [80, -150]
   >>> ip = wx.DataProcessor().fit(turned)
   >>> ip = ip.apply("ip_sign").apply("ip_spikes")
   >>> for note in ip.history_["note"]:
   ...     print(note)
   100% of the chargeability values had the wrong sign. All the signs were exchanged.
   2 spike(s) of 378 values rejected.

A rejected measurement loses its resistivity too, because the inversion reads both together. If the resistivity is
good and the polarization is not, invert the resistivity with :class:`~watex.ERT` before these steps.

.. code-dropdown:: /../scripts/generate_user_guide_processing_lines.py
   :language: python
   :title: View the script of the figures on this page
