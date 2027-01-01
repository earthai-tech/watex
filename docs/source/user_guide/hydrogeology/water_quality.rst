.. _guide-water:

Water quality
=============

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

Control of the analysis
-----------------------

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

Limits for drinking water
-------------------------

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

Choice of a treatment
---------------------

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

Limits for irrigation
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

.. _guide-water-uses:

Drink, irrigate, give to cattle or release
------------------------------------------

One water can be bad to drink and good for a field. ``uses`` compares each sample with the limits of each use: those of the WHO for people, of the FAO for crops
and cattle, and yours for a discharge, in mg/L:

.. code-block:: pycon

   >>> few = {"irrigation": ["fluoride", "arsenic"], "livestock": ["fluoride", "arsenic"]}
   >>> uses = water.uses({"nitrate": 50}, needed=few)
   >>> print(uses.loc[uses["use"] == "irrigation", ["site", "decision", "above"]].to_string())
      site           decision     above
   1    F1  within the limits
   5    F2  within the limits
   9    F3      above a limit  fluoride
   13   F4      above a limit  fluoride

``needed`` names what must be known for a use. By default it is every substance with a limit, and the decision is ``"unknown"`` as long as one is missing. See ``not_measured`` for the
list. A laboratory can also measure cyanide, beryllium, cobalt, lithium, molybdenum and vanadium, which count for crops or near a mine.

To plan a treatment or a field, use :class:`~watex.WaterSource` first: a few samples rarely contain the worst day. See :ref:`guide-mine-water`.

Results of a sample
-------------------

``to_frame`` has one row for each sample, and ``ratios_`` one row for each value and limit, also for those that pass. A table with the
samples in columns is easier to give to a town hall:

.. code-block:: pycon

   >>> water.to_frame()[["site", "tds", "hardness", "sar"]].round(1)
     site    tds  hardness  sar
   0   F1  205.7     169.3  0.5
   1   F2  405.1     223.9  1.3
   2   F3  305.2      38.9  7.7
   3   F4  288.5     269.6  0.8
   >>> table = water.ratios_.pivot_table(index="substance", columns="site", values="ratio")
   >>> table.round(2)
   site         F1    F2    F3    F4
   substance
   arsenic    0.05  0.05  0.40  0.05
   chloride   0.05  0.34  0.06  0.10
   fluoride   0.27  0.20  1.73  0.80
   hardness   0.85  1.12  0.19  1.35
   nitrate    0.08  1.84  0.04  0.20
   sodium     0.07  0.22  0.55  0.15
   sulfate    0.03  0.10  0.05  0.08
   tds        0.21  0.41  0.31  0.29

A value of 0.8 is under the limit and near it. The fluoride of F4 is such a case: no status speaks of it, and a dry year can bring
it above. Look at everything over 0.5, and analyze it again next season.

The ions in milliequivalents show why the balance of F4 is wrong:

.. code-block:: pycon

   >>> ions = ["calcium", "magnesium", "bicarbonate", "chloride", "sulfate"]
   >>> water.milliequivalents_[ions].round(1)
       calcium  magnesium  bicarbonate  chloride  sulfate
   F1      2.4        1.0          3.5       0.3      0.2
   F2      3.0        1.5          2.5       2.4      0.5
   F3      0.4        0.3          4.9       0.4      0.2
   F4      3.7        1.6          3.4       0.7      0.4

The calcium of F4, 3.7 meq/L, is higher than its bicarbonate, 3.4, and there is little chloride or sulfate to carry the rest. Either the
calcium is too high or the bicarbonate too low.

Change with time
----------------

Give one row for each date. The names of the samples can hold the date:

.. code-block:: pycon

   >>> dates = pd.DataFrame(
   ...     {
   ...         "site": ["2023", "2024", "2025", "2026"],
   ...         "Ca": [52, 55, 58, 60],
   ...         "Mg": [13, 14, 16, 18],
   ...         "Na": [20, 28, 36, 45],
   ...         "K": [3, 4, 5, 6],
   ...         "HCO3": [205, 190, 170, 150],
   ...         "Cl": [18, 38, 60, 85],
   ...         "SO4": [10, 15, 20, 25],
   ...         "NO3": [15, 38, 64, 92],
   ...     }
   ... )
   >>> years = wx.WaterQuality().fit(dates)
   >>> years.status_.tolist()
   ['no limit passed', 'no limit passed', 'above a health limit', 'above a health limit']
   >>> years.water_type_.tolist()
   ['Ca-HCO3', 'Ca-HCO3', 'mixed-mixed', 'mixed-Cl']

.. figure:: /images/user_guide/water_with_time.png
   :alt: The values of four years divided by their limits, and the Piper diagram.
   :align: center
   :width: 95%

   The same borehole over four years, with invented values. Left: nitrate, chloride and hardness, each divided by its
   limit. Right: the point moves on the Piper diagram.

The nitrate passed its limit in 2025, but it was already rising in 2024, together with the chloride. When you follow a borehole, the
direction matters before the limit does. Here somebody should look for a latrine or a field uphill.

Treatments at home and in a plant
---------------------------------

``scale`` changes the list of treatments:

.. code-block:: pycon

   >>> for scale in ("home", "village", "plant"):
   ...     plan = water.treatment(scale)
   ...     nitrate = plan[plan["substance"] == "nitrate"]
   ...     print(scale, nitrate["treatment"].tolist())
   home ['reverse osmosis']
   village ['mixing with a better water', 'anion exchange', 'reverse osmosis']
   plant ['mixing with a better water', 'anion exchange', 'reverse osmosis', 'biological treatment']

Nitrate is dissolved and does not settle, so the list is short. For F2, a new borehole away from the source can be cheaper than the
treatment. Read ``caution`` before you propose one:

.. code-block:: pycon

   >>> for text in nitrate["caution"].head(2):
   ...     print("-", text)
   - It needs a second source, analysed too.
   - Remove iron, manganese and turbidity first. Sulfate takes the place of others.

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 26 20 54

   * - Option
     - Default
     - When to change it
   * - ``unit``
     - ``"mg/L"``
     - ``"meq/L"`` or ``"mmol/L"``. A unit in the name of a column has priority
   * - ``limits``
     - WHO, 2026
     - The limits of your country, in mg/L
   * - ``fit(columns=)``
     - found alone
     - A substance was not recognized: ``{"my name": "nitrate"}``
   * - ``fit(sheet=)``
     - the first
     - The analyses are on another sheet of the Excel file
   * - ``plot(kind)``
     - ``"piper"``
     - ``"limits"`` for the values divided by their limits
   * - ``treatment(scale)``
     - ``"plant"``
     - ``"home"`` or ``"village"``

Complete script for your data
-----------------------------

This script reads the file, writes the notes, the tables and the two figures, and one text for each sample:
``python study_water.py laboratory.xlsx --scale village``. Without a file, it uses the four samples of this page.

.. code-dropdown:: /../scripts/study_water.py
   :language: python
   :title: View the script: study_water.py

Detailed guides
---------------

.. toctree::
   :maxdepth: 1

   water_file
   lab_table
   small_groups
   sea_mixing
   field_estimate

.. code-dropdown:: /../scripts/generate_user_guide_water_quality.py
   :language: python
   :title: View the script of the figure on this page
