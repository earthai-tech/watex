.. _guide-processing-points:

Soundings and profiles
======================

A sounding has few values, so one wrong reading can move the rock by several metres. A profile has one value at each
station, so one wrong reading looks like a fracture. These steps find such values and correct the curve, before the
inversion or the choice of a station. :ref:`guide-processing-steps` explains how to apply, undo and repeat them.

A sounding with errors
----------------------

This sounding is simulated: 2 m of soil, 18 m of clay, and the rock at 20 m. The noise is 2 percent. Three errors were
added: the values at AB/2 = 10 m and 100 m are wrong, and the last part of the curve, measured with a longer MN, is 30
percent too high.

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> ab2 = [1, 1.5, 2, 3, 4, 6, 4, 6, 8, 10, 15, 20, 30]
   >>> field = pd.DataFrame(
   ...     {
   ...         "ab2": [*ab2, 20, 30, 40, 60, 80, 100, 150],
   ...         "mn2": [0.3] * 6 + [1.0] * 7 + [5.0] * 7,
   ...         "resistivity": [
   ...             148.0, 142.0, 135.9, 112.3, 88.5, 58.4, 95.8,
   ...             60.9, 43.5, 73.8, 35.1, 38.5, 46.9, 49.4,
   ...             61.5, 79.2, 115.3, 150.5, 93.1, 266.5,
   ...         ],
   ...     }
   ... )
   >>> raw = wx.VerticalSounding(n_layers=3).fit(field)
   >>> print(f"rock at {raw.depth_[-1]:.0f} m, misfit {raw.misfit_:.0f} %")
   rock at 29 m, misfit 18 %

The inversion puts the rock 9 m too deep. The misfit of 18 percent, far over the noise, says that something is wrong.

Spikes
~~~~~~

``spikes`` compares each value with its neighbours. The jumps of MN are taken out first, so they are not spikes.

.. code-block:: pycon

   >>> work = wx.DataProcessor().fit(field).apply("spikes")
   >>> work.table_.loc[~work.table_["use"], "ab2"].tolist()
   [10.0, 100.0]
   >>> model = wx.VerticalSounding(n_layers=3).fit(work.data_)
   >>> print(f"rock at {model.depth_[-1]:.0f} m, misfit {model.misfit_:.0f} %")
   rock at 21 m, misfit 1 %

Without these two values, the rock is at 21 m, close to the true 20 m. A value is a spike if it differs by more than
``limit`` times the noise of the curve (4), and by more than ``least`` percent (20). Use a smaller ``limit`` to find
more, and check each one: the good values may go too. With ``action="replace"``, the step writes the value of the line
between the neighbours instead of rejecting.

Rise over 45 degrees
~~~~~~~~~~~~~~~~~~~~

On logarithmic axes, the curve cannot rise by more than 45 degrees if the layers are horizontal. The steepest rise is
over an insulating rock, where the apparent resistivity grows as AB/2. A fall can be steeper.

``steep`` rejects the values that break this rule. It needs no idea of the noise, so it is a good check of a curve with
few values.

.. code-block:: pycon

   >>> check = wx.DataProcessor(["steep"]).fit(field)
   >>> check.table_.loc[~check.table_["use"], "ab2"].tolist()
   [10.0, 100.0]

If many values break the rule, the ground is not layered there, and a sounding is not the right method. ``tolerance`` is
what the noise can add (10 percent).

Join the MN segments
~~~~~~~~~~~~~~~~~~~~

The curve jumps when the operator changes MN, because the ground near the electrodes M and N is not the same.
``segments`` moves each part, up or down, until they agree where they share an AB/2.

.. code-block:: pycon

   >>> work = work.apply("segments", to="smallest")
   >>> work.history_["note"].iloc[-1]
   'Segments multiplied: MN/2 = 0.3 m by 1, MN/2 = 1 m by 0.941, MN/2 = 5 m by 0.726.'

The part measured with MN/2 = 5 m was 30 percent too high, and 0.726 brings it back to the level of the first part.
Nothing in the data says which part is right, so by default they all move to their mean. ``to`` can keep the smallest or
the largest MN. A jump under 5 percent stays (``least``).

.. note::

   :class:`~watex.VerticalSounding` already finds the jump of each MN: see its ``segments_``. Join the parts to read the
   curve, to compare it with master curves, or for another program.

Smooth and regular values
~~~~~~~~~~~~~~~~~~~~~~~~~

``smooth`` fits a small parabola around each value [#cleveland]_, and ``even_spacings`` reads the curve at regular AB/2.

.. code-block:: pycon

   >>> work = work.apply("smooth").apply("even_spacings", per_decade=8)
   >>> work.history_["note"].tolist()[-2:]
   ['Curve smoothed: 1.2% at most.', '18 value(s) read again at 18 AB/2.']

Both are for reading and comparing curves. They add no information, and after them the misfit looks better than the
measurements are. Do not use them only to lower the misfit.

A profile with errors
---------------------

This profile is simulated too. A fracture is at 200 m, in a rock of 300 ohm.m. The values at 80 m and 310 m are wrong,
and three stations were skipped.

.. code-block:: pycon

   >>> random = np.random.default_rng(0)
   >>> station = np.arange(0, 400, 10)
   >>> shape = np.exp(-(((station - 200) / 20) ** 2))
   >>> rho = 300 * np.exp(-0.9 * shape + random.normal(0, 0.05, 40))
   >>> rho[[8, 31]] *= [3, 0.4]
   >>> line = pd.DataFrame({"station": station, "resistivity": rho})
   >>> line = line.drop(index=[13, 25, 26])
   >>> work = wx.DataProcessor(["spikes", "missing", "smooth"]).fit(line)
   >>> work.table_.loc[~work.table_["use"], "station"].tolist()
   [80.0, 310.0]
   >>> work.history_["note"].iloc[1]
   '5 station(s) filled, one each 10 m.'

.. figure:: /images/user_guide/soundings_profiles_corrected.png
   :alt: A sounding and a profile before and after the corrections, with the rejected values.
   :align: center
   :width: 95%

   Left: the sounding, with its spikes rejected and its MN segments joined. Right: the profile.

On the left, the jump at 20 m and 30 m is gone, and the curve rises without a break. On the right, the two false
anomalies are rejected, and the fracture at 200 m keeps its shape.

On a profile, ``spikes`` is a Hampel filter [#pearson]_: it compares each station with the median of its neighbours. A
value that continues the fall of its neighbours is not a spike, so the lowest value of a fracture stays.

.. warning::

   A low value at one station can be a narrow fracture, or an error. The data cannot say which. Measure this station
   again, or use ``side="high"`` to reject only the high values.

``missing`` fills the skipped and the rejected stations from their neighbours. A hole of more than two stations stays
empty (``most``), because the ground there is not known. Never drill at a station that was only calculated.

Trend along the profile
~~~~~~~~~~~~~~~~~~~~~~~

The resistivity can change slowly along a line, for example where the soil becomes thicker. A fracture in the resistive
part is then hard to compare with one in the conductive part. ``trend`` removes the slow change, and keeps the median.

.. code-block:: pycon

   >>> tilted = line.assign(
   ...     resistivity=line["resistivity"] * np.exp(line["station"] / 400)
   ... )
   >>> steps = ["spikes", "trend"]
   >>> flat = wx.DataProcessor(steps).fit(tilted)
   >>> data = flat.data_.set_index("station")["resistivity"]
   >>> print(f"{data.loc[:100].median():.0f} and {data.loc[300:].median():.0f}")
   413 and 413

The two ends are now at the same level. Without ``length``, the step removes a straight line, whose slope is the median
of all the slopes [#sen]_, so an anomaly does not turn it. If the slope is not clear, nothing changes. With ``length``,
it removes any change slower than this distance: take five times the width of an anomaly, or more.

After this step the values are no longer true resistivities. Use them to compare anomalies, not to name a rock.

Place of the stations
~~~~~~~~~~~~~~~~~~~~~

``move_stations`` corrects the distances: a line measured from the other end, a start that is not at 0, or a wrong step.
``stations`` keeps a range, or leaves out a part near a fence or a pipe.

.. code-block:: pycon

   >>> work = wx.DataProcessor().fit(line)
   >>> work = work.apply("move_stations", shift=1000, reverse=True)
   >>> work.history_["note"].iloc[-1]
   'Line reversed: it goes from 1000 to 1390 m.'
   >>> work = work.apply("stations", low=1100, high=1130, part="inside")
   >>> work.n_rejected_
   3

There are four places from 1100 m to 1130 m, but one of them is a station that was skipped.

``even_stations`` reads the profile at a regular distance, for methods that need it or to compare two lines.

All the steps
-------------

Apply them in this order: places, spikes, jumps, holes, and smoothing at the end if it is needed.

.. list-table::
   :header-rows: 1
   :widths: 22 16 62

   * - Step
     - Data
     - What it does
   * - ``spacings``, ``stations``
     - VES, ERP
     - Keep a range of AB/2 or of stations
   * - ``move_stations``
     - ERP
     - Move, scale or reverse the line
   * - ``factor``
     - Both
     - Multiply by a number, if the geometric factor or the unit was wrong
   * - ``repeats``
     - Both
     - Average the values measured twice at the same place, with the same MN
   * - ``spikes``
     - Both
     - Reject or replace single values far from their neighbours
   * - ``steep``
     - VES
     - Reject a rise over 45 degrees
   * - ``segments``
     - VES
     - Join the parts measured with different MN
   * - ``missing``
     - ERP
     - Fill the small holes
   * - ``trend``
     - ERP
     - Remove a slow change along the line
   * - ``smooth``
     - Both
     - Lower the noise
   * - ``even_spacings``, ``even_stations``
     - VES, ERP
     - Read the curve at regular places

.. rubric:: References

.. [#cleveland] The smoothing with a small fit around each value:

.. paper:: Cleveland (1979)
   :doi: 10.1080/01621459.1979.10481038

   Cleveland, W. S. (1979). Robust locally weighted regression and smoothing scatterplots. *Journal of the American
   Statistical Association*, **74**, 829–836.

.. [#pearson] The Hampel filter and its settings:

.. paper:: Pearson et al. (2016)
   :doi: 10.1186/s13634-016-0383-6

   Pearson, R. K., Neuvo, Y., Astola, J., Gabbouj, M. (2016). Generalized Hampel filters. *EURASIP Journal on Advances
   in Signal Processing*, **2016**, 87.

.. [#sen] The median of the slopes:

.. paper:: Sen (1968)
   :doi: 10.1080/01621459.1968.10480934

   Sen, P. K. (1968). Estimates of the regression coefficient based on Kendall's tau. *Journal of the American
   Statistical Association*, **63**, 1379–1389.

.. code-dropdown:: /../scripts/generate_user_guide_soundings_profiles.py
   :language: python
   :title: View the script of the figure on this page
