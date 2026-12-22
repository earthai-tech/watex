.. _guide-water:

Check the water before people drink it
======================================

A borehole can give plenty of water that nobody should drink. The laboratory returns
twenty numbers for each sample, and two questions matter first: is the analysis itself
correct, and does a substance pass its limit? The four analyses below are invented, with
values that are usual in fractured rock. Use one row for each sample:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> lab = pd.DataFrame(
   ...     {
   ...         "site": ["F1", "F2", "F3", "F4"],
   ...         "Ca": [48, 60, 9, 75],
   ...         "Mg": [12, 18, 4, 20],
   ...         "Na": [14, 45, 110, 30],
   ...         "K": [2, 6, 3, 4],
   ...         "HCO3": [214, 150, 300, 210],
   ...         "Cl": [12, 85, 15, 25],
   ...         "SO4": [8, 25, 12, 20],
   ...         "NO3": [4, 92, 2, 10],
   ...         "F": [0.4, 0.3, 2.6, 1.2],
   ...         "As (µg/L)": ["<1", "<1", "4", "<1"],
   ...     }
   ... )
   >>> water = wx.WaterQuality().fit(lab)

Values are in mg/L, unless a column names another unit, as the arsenic does here.
``"<1"`` means below what the laboratory can detect, and WATex takes half of it.
French names such as ``Chlorures`` are recognized too.

Is the analysis correct?
------------------------

Water has no electrical charge, so its positive and negative ions must balance. In
milliequivalents per litre, the :term:`ionic balance` error is

.. math::
   :label: eq-ionic-balance

   e = 100\,\frac{\sum \text{cations} - \sum \text{anions}}
                 {\sum \text{cations} + \sum \text{anions}}

It is not about the quality of the water. It finds a wrong unit, a missing ion or a
mistake of the laboratory:

.. code-block:: pycon

   >>> water.to_frame()[["site", "balance_error", "water_type"]].round(1)
     site  balance_error water_type
   0   F1           -0.7    Ca-HCO3
   1   F2           -2.2   mixed-Cl
   2   F3           -1.0    Na-HCO3
   3   F4           17.3    Ca-HCO3
   >>> [note for note in water.fit_log_ if "balance" in note]
   ['The ionic balance is wrong by more than 10% for F4. Check the units, or ask for a new analysis.']

The first three are within 5 percent, which is good. F4 is not: it has more calcium than
its anions can carry. Above 10 percent, ask for a new analysis before you
use the numbers.

Does it pass a limit?
---------------------

``exceedances_`` gives each limit that a sample passes, those for health first:

.. code-block:: pycon

   >>> columns = ["site", "substance", "value", "limit", "kind"]
   >>> water.exceedances_[columns].round(1)
     site substance  value  limit           kind
   0   F2   nitrate   92.0   50.0         health
   1   F3  fluoride    2.6    1.5         health
   2   F4  hardness  269.6  200.0  acceptability
   3   F2  hardness  223.9  200.0  acceptability

F2 has too much nitrate, with chloride as its main anion. The two together often come
from latrines, manure or fertilizer near the borehole. F3 is different: a sodium water
with little calcium keeps more fluoride of the rock dissolved, so the source is probably
the rock itself. Hardness is no danger for health. It leaves scale in
the pots and uses more soap.

.. figure:: /images/user_guide/water_piper_and_limits.png
   :alt: Piper diagram of four samples, and each substance divided by its limit.
   :align: center
   :width: 100%

   Left: the Piper diagram, ``water.plot()``. Right: each value divided by its limit,
   ``water.plot("limits")``. The scale is logarithmic, and what is right of the line
   passes the limit.

The :term:`Piper diagram` compares the origin of the samples and not their quality. F1
and F4 are close together: rain water that dissolved calcium in the soil. F3 stands
alone on the sodium side, and F2 moves toward chloride and nitrate.

The limits are those of the World Health Organization. A country can have stricter ones,
and ``limits`` replaces the values that you name, in mg/L. With 1 mg/L of fluoride, F4
is above a limit for health too:

.. code-block:: pycon

   >>> strict = wx.WaterQuality(limits={"fluoride": 1.0}).fit(lab)
   >>> strict.status_.tolist()
   ['no limit passed', 'above a health limit', 'above a health limit', 'above a health limit']

.. warning::

   No status says that a water is safe. ``"no limit passed"`` covers only the substances
   in your file, and no chemical analysis sees germs. Have *E. coli* counted before
   people drink the water. A column ``e_coli`` is compared as well.

Which treatment can help?
-------------------------

``treatment()`` compares the part to remove with what each treatment usually removes.
``"home"`` keeps only what a family can use, ``"village"`` adds what a small supply can
run, and by default every treatment is shown:

.. code-block:: pycon

   >>> plan = water.treatment()
   >>> columns = ["treatment", "needed", "removes", "enough"]
   >>> plan.loc[plan["substance"] == "fluoride", columns].round()
                       treatment  needed  removes   enough
   6            bone char filter    42.0      NaN  to test
   7           activated alumina    42.0     80.0      yes
   8  coagulation and filtration    42.0     50.0      yes
   9             reverse osmosis    42.0     80.0      yes

F3 must lose almost half of its fluoride. ``"to test"`` means that the sources give no
figure, not that the treatment is weak: bone char is common in villages. The ``caution``
column says what each treatment needs, and ``also_treats`` which other limits of the
sample it helps with.

Some treatments harm. Boiling kills germs but concentrates nitrate, so it is marked
``"avoid"`` for a sample such as F2 if it also has *E. coli*.

.. warning::

   This is a first choice, not a design. Test the treatment on your own water, and ask a
   specialist before you build it.

Can it water a field?
---------------------

Plants and soils have other limits. ``irrigation_`` gives the restriction for each
problem, after the FAO:

.. code-block:: pycon

   >>> water.irrigation_[["salinity", "sodium", "chloride"]]
      salinity    sodium chloride
   F1     none      none     none
   F2     none      none     none
   F3     none  moderate     none
   F4     none      none     none
   >>> water.sar_.round(1)
   array([0.5, 1.3, 7.7, 0.8])

The second result is the :term:`sodium adsorption ratio`. F3 has much sodium for its
calcium and magnesium, and is a problem for sensitive plants. The effect on the soil
needs the conductivity, which these analyses do not have, so that column stays empty.

Go further
----------

.. toctree::
   :maxdepth: 1

   water_file

.. code-dropdown:: /../scripts/generate_user_guide_water_quality.py
   :language: python
   :title: View the script of the figure on this page
