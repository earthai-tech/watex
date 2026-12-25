.. _guide-households:

Water supply: Interview households
==================================

A flow says what a borehole gives, not what people get. A few questions to some families show the water that they use, the time that they lose and
the kind of source. :class:`~watex.HouseholdSurvey` turns the answers into numbers for each village, with their interval.

Answers of the families
-----------------------

One row is one household. The file :download:`interviews.csv <data/interviews.csv>` has 40 invented interviews in each of three villages:

.. code-block:: pycon

   >>> import pandas as pd
   >>> import watex as wx
   >>> answers = pd.read_csv("interviews.csv")
   >>> answers.head(2)
     village  people  source  collection_time  volume
   0       A       8  forage              5.0   134.0
   1       A      10  forage             11.0   277.0

``collection_time`` is the time to go, wait and come back (minutes), and ``volume`` the water of the household for one day (litres). Every question is
optional. Only these columns are read, so a name or a telephone number stays out of the results.

Service ladder
--------------

WHO and UNICEF compare countries with a ladder of five steps. WATex uses the same one:

.. code-block:: pycon

   >>> villages = pd.DataFrame(
   ...     {"site": ["A", "B", "C"], "population": [800, 1900, 2600]}
   ... )
   >>> survey = wx.HouseholdSurvey().fit(answers, villages)
   >>> survey.ladder_[["basic", "limited", "unimproved"]].round(2)
                     basic  limited  unimproved
   site
   A                  0.90     0.03        0.07
   B                  0.51     0.15        0.20
   C                  0.16     0.16        0.33
   all the villages   0.40     0.14        0.24

.. figure:: /images/user_guide/household_ladder.png
   :alt: Bars of three villages and of all of them, with the part of the people on each step of the service ladder.
   :align: center
   :width: 85%

   The numbers count people, not families. In village C, 36 percent drink surface water.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Step
     - Meaning
   * - Safely managed
     - Improved, at home, available when needed, and without contamination
   * - Basic
     - Improved, in 30 minutes or less
   * - Limited
     - Improved, in more than 30 minutes
   * - Unimproved
     - A well or a spring without protection
   * - Surface water
     - River, lake or pond

A borehole, a tap, a protected well and rainwater are improved sources. "Puits" or "well" alone is not enough: write if it is protected. The first step
needs the answers ``on_premises``, ``available`` and ``safe``, and WATex never supposes them. ``sources`` adds the words of your language.

Interval of each number
-----------------------

.. code-block:: pycon

   >>> table = survey.intervals_
   >>> table = table[table["value"] == "basic_share"]
   >>> table[["site", "households", "mean", "low", "high"]].round(2)
                   site  households  mean   low  high
   2                  A          40  0.90  0.78  0.96
   10                 B          40  0.51  0.37  0.65
   18                 C          40  0.16  0.08  0.29
   26  all the villages         120  0.40  0.32  0.47

The interval holds the true value 9 times in 10. On simulated villages, it did so in 86 to 92 percent of them.
Fewer than 10 interviews give no number.

.. figure:: /images/user_guide/household_litres.png
   :alt: Water for one person each day in three villages, with intervals.
   :align: center
   :width: 85%

   ``survey.plot("litres")``. The number beside each village is that of its interviews.

Number of families to visit
---------------------------

.. code-block:: pycon

   >>> survey.households_needed(error=0.1)
   83
   >>> survey.households_needed(error=0.1, households=120)
   50

So 83 interviews give a part of the people within 10 points of percent, and 50 are enough in a village of 120 households. Do a small survey first: the
sizes of the families change the answer.

From the interviews to the priority
-----------------------------------

``villages_`` goes directly to :class:`~watex.PriorityIndex`. Its columns such as ``litres_error`` make the interval of a village wider when few
families were asked:

.. code-block:: pycon

   >>> index = wx.PriorityIndex(n_first=1).fit(survey.villages_)
   >>> index.ranking_.index.tolist()
   ['C', 'B', 'A']

Join it with the table of :class:`~watex.WaterPoints` with ``merge(..., on="site")`` to have both.

Rules for a good survey
-----------------------

- Choose the households by chance. The families near the road or near the pump are not like the others, and no calculation corrects this.
- If some had more chance to be chosen, give ``weight``: 1 divided by this chance.
- Ask in the dry season and in the rainy season, and fit one survey for each.
- Ask for the consent of the family, and keep the names in another file.

.. code-dropdown:: /../scripts/generate_user_guide_households.py
   :language: python
   :title: View the script of the figures on this page
