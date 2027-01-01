.. _theory-water-alerts:

Alerts and probes of a station
==============================

A station sends a value :math:`x_i` at each step. This page gives the equations of :class:`~watex.WaterWatch`, :class:`~watex.ProbeCorrection`, :class:`~watex.AlertReview`,
:class:`~watex.StationNetwork` and :class:`~watex.StationPower`. All of them can be checked by hand.

Why three standard deviations cry often
---------------------------------------

The usual rule says that a value is unusual when :math:`|x_i - m| > 3 s`, with the mean :math:`m` and the standard deviation :math:`s` of the last days. For a normal law, chance alone passes this limit with the
probability 0.0027. A station with four probes and a measurement every 15 minutes makes :math:`4 \times 96` tests in a day, so

.. math::
   :label: eq-three-sigma

   4 \times 96 \times 0.0027 \approx 1

false alert each day. Real rivers are worse in two ways. Their values follow each other, and a flood makes :math:`s` so large that a pollution of the next days stays under it.

Change of the water
-------------------

WATex looks at the change, and not at the level. The turbidity and the conductivity vary by factors, so :math:`y = \ln x`. For the pH, the temperature and the oxygen, :math:`y = x`. The change over a time :math:`h` is

.. math::
   :label: eq-water-change

   c_i = y_i - \operatorname{median} \left( y_{i-n}, \ldots, y_{i-1} \right)

with the :math:`n` values of the last :math:`h`. It is unusual when

.. math::
   :label: eq-water-limit

   |c_i| > \max \left( c_{\min}, \; k \, Q_{0.9} \right)

:math:`Q_{0.9}` is the 90 percent quantile of :math:`|c|` in the last 14 days, without the last :math:`h`, so that a pollution does not hide itself. :math:`k` is the ``sensitivity``, 3. A quantile does not move when one day of fourteen is
strange, and a standard deviation does. :math:`c_{\min}` is a change that a probe makes alone, such as a factor of 1.5 for the turbidity, 1.1 for the conductivity or 0.3 for the pH.

Two measurements in a row, on the same side, make an alert. It lasts until the water is back within the limit of its earlier median, or for two days. If a new sudden change takes the water farther from this median, more than 6 hours after the beginning, it is a new alert.

A sudden and a slow pollution
-----------------------------

A median of the last 6 hours follows a slow pollution, and :math:`c_i` stays small. If :math:`y` rises at the rate :math:`r`, the median is late by about half of :math:`h`, so :math:`c \approx r h / 2`. A turbidity multiplied by 4 in 24 hours gives a factor of

.. math::
   :label: eq-slow-pollution

   \exp \left( \frac{\ln 4}{24} \times \frac{6}{2} \right) = 1.19

which is under the smallest limit, 1.5. With :math:`h` of two days, the factor is 2 after one day and continues to rise. This is why WATex looks at both times. On the five real series of :ref:`guide-water-alerts`, the second time raises the part of the slow pollutions that is seen from 5 to
58 percent, and the false alerts from 0.3 to 0.5 in a month.

Floods
------

A flood is a fast change that is natural. WATex recognizes it when the level or the flow has risen, above its lowest value of two days, by more than 90 percent of the earlier rises, or when more than 5 mm of rain fell in a day. The sudden changes are then not alerts. The slow ones are not
looked for until two days after, because the flood is still in the median.

.. _theory-probe-correction:

Correction of a probe
---------------------

At a visit, the probe shows :math:`b` in the river, then :math:`a` once it is clean, and :math:`g` in a standard solution whose value is :math:`s`. If the river itself went from :math:`r_b` to :math:`r_a` during the cleaning, the dirt and the drift are (Wagner and others, 2006)

.. math::
   :label: eq-probe-errors

   e_f = \frac{\left( a - b \right) - \left( r_a - r_b \right)}{b}, \qquad
   e_d = \frac{s - g}{g}

For the pH, the temperature and the oxygen, nothing is divided. The error was zero after the visit before, at :math:`t_0`, and it is :math:`e = e_f + e_d` at this one, at :math:`t_1`. Between both, it is supposed to grow at a constant rate:

.. math::
   :label: eq-probe-correction

   \hat{x}(t) = x(t) \left( 1 + \frac{t - t_0}{t_1 - t_0} \, e \right)

The class of a value follows :math:`\left( |e_f| + |e_d| \right)`, multiplied by the same fraction of time. Two opposite errors can cancel in :math:`e`, but the record is not better.

What a few events prove
-----------------------

If :math:`k` of :math:`n` events were seen, the true part :math:`p` is not :math:`k / n`. Its range with the confidence :math:`1 - \alpha` comes from the beta law (Clopper and Pearson, 1934):

.. math::
   :label: eq-seen-events

   p_{\min} = B^{-1} \left( \tfrac{\alpha}{2};\, k,\, n - k + 1 \right), \qquad
   p_{\max} = B^{-1} \left( 1 - \tfrac{\alpha}{2};\, k + 1,\, n - k \right)

.. list-table:: Lowest true part when all the events were seen, with a confidence of 95 percent
   :header-rows: 1
   :widths: 34 16 16 17 17

   * - Events
     - 3
     - 6
     - 10
     - 30
   * - Lowest part
     - 29 %
     - 54 %
     - 69 %
     - 88 %

Time between two stations
-------------------------

Let :math:`u` and :math:`v` be the logarithms of two records, less their median of one day. WATex takes the delay that makes them most alike:

.. math::
   :label: eq-station-delay

   \tau = \arg\max_{0 \le \tau \le \tau_{\max}} \operatorname{cor} \left( u(t), \; v(t + \tau) \right)

An alert at the time :math:`t` at the station :math:`j` is then brought back to :math:`t - \sum_{i<j} \tau_i`, the time when the same water passed the first station. Alerts that are close in this time are one pollution, and it came in just above the first station that saw it.

Energy of a day
---------------

A part with the voltage :math:`U` and the current :math:`I`, in mA, works during :math:`d` seconds, :math:`N` times each day:

.. math::
   :label: eq-station-energy

   E = \sum \frac{U I}{1000} \, \frac{N d}{3600}, \qquad
   C \ge \frac{n E}{f}, \qquad P \ge \frac{E}{H \left( 1 - \ell \right)}

:math:`C` is the battery (Wh) for :math:`n` days without sun, with the part :math:`f` that can be used. :math:`P` is the panel (W), with :math:`H` hours of full sun in the worst month, and the losses :math:`\ell`.

References
----------

The correction of the probes and the classes of a record:

.. paper:: Wagner et al. (2006)
   :doi: 10.3133/tm1D3

   Wagner, R. J., Boulger, R. W., Oblinger, C. J., Smith, B. A. (2006). Guidelines and standard procedures for continuous water-quality monitors: station operation, record computation, and data reporting. *U.S. Geological Survey Techniques and Methods* 1-D3.

Unusual values in the records of river probes:

.. paper:: Leigh et al. (2019)
   :doi: 10.1016/j.scitotenv.2019.02.085

   Leigh, C., Alsibai, O., Hyndman, R. J., Kandanaarachchi, S., King, O. C., McGree, J. M., Neelamraju, C., Strauss, J., Talagala, P. D., Turner, R. D. R., Mengersen, K., Peterson, E. E. (2019). A framework for automated anomaly detection in high frequency water-quality data from
   in situ sensors. *Science of the Total Environment*, **664**, 885-898.

The range of a part:

.. paper:: Clopper and Pearson (1934)
   :doi: 10.1093/biomet/26.4.404

   Clopper, C. J., Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, **26** (4), 404-413.
