.. _guide-sea-mixing:

Water quality: Share of sea water and origin of metals
======================================================

Near a coast, rivers and boreholes mix with sea water. Two questions follow: how much sea water is there, and do the metals come from it?
:class:`~watex.SeawaterMixing` takes the share of sea water from the chloride. It then compares every other substance with what this mixing alone
would give.

Two rivers down to a lagoon
---------------------------

The file :download:`estuary.csv <data/estuary.csv>` holds two invented rivers with nine stations each, in mg/L. The first station of each one is far from
the sea.

.. code-block:: pycon

   >>> import watex as wx
   >>> mixing = wx.SeawaterMixing(group="river").fit("estuary.csv")
   >>> mixing.samples_.groupby("group")["sea_share"].max().round(1)
   group
   North     2.9
   South    11.6
   Name: sea_share, dtype: float64

``sea_share`` is in percent of the water. A small share is enough to spoil a source: with 1.3 percent of sea water, the chloride already reaches
250 mg/L, where the taste becomes a problem.

.. figure:: /images/user_guide/sea_mixing_shares.png
   :alt: Share of sea water in eighteen samples of two rivers.
   :align: center
   :width: 85%

   ``mixing.plot("shares")``. The black lines are two standard errors.

Origin of each substance
------------------------

.. code-block:: pycon

   >>> names = ["substance", "from_sea", "origin", "above", "below", "trend"]
   >>> mixing.substances_[names].round(0)
        substance  from_sea               origin  above  below           trend
   0      calcium      34.0  sea water and basin      0      0           rises
   1    magnesium      80.0            sea water      0      0           rises
   2       sodium      93.0            sea water      0      0           rises
   3    potassium      72.0  sea water and basin      0      0           rises
   4  bicarbonate       2.0    not the sea water      0      0  no clear trend
   5      sulfate      86.0            sea water      0      0           rises
   6         iron       0.0    not the sea water      0      8           falls
   7         lead       0.0    not the sea water      1      0  no clear trend
   8    manganese       0.0    not the sea water     12      0           rises
   9         zinc       0.0    not the sea water      1      0           rises

``from_sea`` is the part of the measured content that the sea water brings, in percent. ``above`` and ``below`` count the samples that are far from the
mixing.

- **Iron** falls faster than the mixing. In a real estuary, the salt makes it settle on the bed.
- **Manganese** rises with the sea water, but the sea does not bring it: the open ocean has almost none. The mud, a town or a harbour
  can.
- **Zinc** was invented without any trend. It "rises" by chance, with a p-value just under 0.05: with ten substances, one or two such cases are
  usual. Look at ``p_value`` before you trust a trend.

A substance that rises with the salt does not always come from the sea. This is the most common mistake with metals in an estuary.

.. figure:: /images/user_guide/sea_mixing_deviations.png
   :alt: Ten substances divided by what the mixing gives.
   :align: center
   :width: 85%

   ``mixing.plot()``. At 1, the mixing explains the content.

.. figure:: /images/user_guide/sea_mixing_iron.png
   :alt: Iron against the share of sea water, far under the two mixing lines.
   :align: center
   :width: 85%

   ``mixing.plot("mixing", substance="iron")``. Each river has its own line, because its fresh water is different.

Choice of the fresh water
-------------------------

By default, WATex takes the sample with the least chloride in each group, and says so in the log. If this sample already holds sea
water, all the shares are too low. Name better ones when you can:

.. code-block:: pycon

   >>> named = wx.SeawaterMixing(group="river", fresh=["N1", "N2", "S1"])
   >>> named = named.fit("estuary.csv")

``fresh`` also takes the contents themselves, such as ``{"chloride": 9, "iron": 0.9}``. With three samples or more, their spread replaces
``fresh_error``.

The contents of the sea are those of the standard sea water, and of the open ocean for the metals. A lagoon or a harbour has more metals. If you
have an analysis of your sea water, give it with ``sea={"iron": 0.05}``.

A check of the sodium
---------------------

Sea water brings sodium and chloride in a fixed ratio. When the sodium is far too low, WATex warns you:

.. code-block:: pycon

   >>> import pandas as pd
   >>> wrong = pd.read_csv("estuary.csv")
   >>> wrong["Na"] = 0.3 * wrong["Na"]
   >>> doubt = wx.SeawaterMixing(group="river").fit(wrong)
   >>> print(doubt.fit_log_[-1])
   Sodium is only 31% of what the mixing brings. A coastal aquifer can hold a part of it, but a wrong analysis looks the same. The cations are also too few for the anions, so ask the laboratory to check the sodium.

In an aquifer, an exchange of ions with the clay removes sodium and gives calcium. The column ``excess_meq`` of ``deviations_`` shows both in
meq/L, so you can compare them.

Conductivity instead of chloride
--------------------------------

A probe gives the conductivity at once. It does not grow in proportion to the sea water, so WATex turns it into a salinity first:

.. code-block:: pycon

   >>> probe = pd.DataFrame(
   ...     {"site": ["P1", "P2", "P3"], "conductivity": [90, 1100, 3300]}
   ... )
   >>> quick = wx.SeawaterMixing(tracer="conductivity").fit(probe)
   >>> quick.sea_share_.round(1).tolist()
   [0.0, 1.4, 4.8]

The conductivity must be in µS/cm at 25 °C. It is less sure than the chloride in water with little salt, where other ions carry the current.

Limits of the method
--------------------

- It takes one fresh water and one sea water. A tributary or a saline spring in between breaks the line.
- Chloride from waste water or salt rocks is counted as sea water.
- Below 1 percent of sea water, the mixing says little.
- A sample counts as above or below when it is more than two standard errors away. On simulated estuaries, 3 to 4 percent of the samples were named wrongly.
- One campaign shows one tide and one season.

To compare the two rivers with each other, use :ref:`GroupComparison <guide-small-groups>`.

Method of the calculation
-------------------------

With :math:`C` the chloride of the sample, the share of sea water is

.. math::
   :label: eq-sea-share

   f = \frac{C - C_\text{fresh}}{C_\text{sea} - C_\text{fresh}}

and the mixing gives, for each substance, :math:`f\,S_\text{sea} + (1 - f)\,S_\text{fresh}`.

.. paper:: Hutton and Roy (2023)
   :doi: 10.1007/s12237-023-01211-z

   Hutton, P. H., Roy, S. B. (2023). Extension of the Practical Salinity Scale to Estimate Major Ion Concentrations: Application to the San
   Francisco Estuary. *Estuaries and Coasts*, **46**, 1375-1386.

The main ions of the sea come from the reference composition of Millero et al. (2008), and the metals from the `table of the elements in the ocean
<https://www.mbari.org/know-your-ocean/periodic-table-of-elements-in-the-ocean/summary-table/>`_ of MBARI. The salinity follows the practical salinity scale of 1978.

.. code-dropdown:: /../scripts/generate_user_guide_sea_mixing.py
   :language: python
   :title: View the script of the figures on this page
