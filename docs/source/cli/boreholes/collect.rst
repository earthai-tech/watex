.. _cli-collect:

watex collect: one table for many sites
=======================================

.. rst-class:: wx-app-lead

Join the surveys of many sites in one table, with one row for each site. It is the table that
:ref:`watex rank <cli-rank>` needs.

First run
---------

.. code-block:: console

   $ watex example campaign bagoue
   Written: 10 files in bagoue
   $ watex collect sites.csv --erp "bagoue/profiles/*.csv" --ves "bagoue/soundings/*.csv"
   4 sites, 13 columns
        site  resistivity  power  magnitude shape type   sfi  resistivity_1
   Village_A          321    100        282     V   EC 1.365          251.3
   Village_B          552     40         56     U   NC 1.333            253
   Village_C          185    110        387     U   EC 1.235          251.8
   Village_D          496     60        103     U   CP  1.35          246.7
   Written: sites.csv

The example writes a folder with the profiles and the soundings of four villages, which are
**simulated**. The command reads the eight files, measures each one as :ref:`watex erp <cli-erp>` and :ref:`watex ves <cli-ves>` do,
and writes the table.

The screen shows the first columns only. ``sites.csv`` has them all: the parameters of the profile, then
the layers of the sounding, from ``resistivity_1`` at the top.

What the command does
---------------------

1. It finds the files, and takes the name of each one as that of the site.
2. It runs :ref:`watex erp <cli-erp>` on each profile and :ref:`watex ves <cli-ves>` on each sounding, with the same settings
   for all.
3. It puts the results of one site in one row, and adds the columns of ``--sites``.
4. It writes the table, and shows its beginning.

Names of the files
------------------

The name of a file is that of its site, so ``profiles/Village_A.csv`` and ``soundings/Village_A.csv`` go in
the same row. A site with only one of them has empty cells for the other.

What you know about the sites
-----------------------------

``--sites`` adds the columns of another table, such as the rock or the coordinates. It needs a column
``site``:

.. code-block:: console

   $ watex collect sites.csv --erp "bagoue/profiles/*.csv" --sites bagoue/places.csv
   4 sites, 7 columns
        site  resistivity  power  magnitude shape type   sfi
   Village_A          321    100        282     V   EC 1.365
   Village_B          552     40         56     U   NC 1.333
   Village_C          185    110        387     U   EC 1.235
   Village_D          496     60        103     U   CP  1.35
   Written: sites.csv

Names of the columns
--------------------

``--erp-columns`` and ``--ves-columns`` are the ``--columns`` of the profiles and of the soundings. All
the files of one kind must have the same names:

.. code-block:: bash

   watex collect sites.csv --erp "profiles/*.csv" --erp-columns Point=station

Files that cannot be used
-------------------------

One bad file stops the command, and the message names it. ``--skip-errors`` leaves it out instead, and
says so. Here the soundings are given as profiles by mistake:

.. code-block:: console

   $ watex collect sites.csv --erp bagoue/profiles/Village_A.csv bagoue/soundings/Village_B.csv --skip-errors
   watex: warning: bagoue/soundings/Village_B.csv is left out: Column 'station' not found, and there are no coordinates to compute it. Columns are: AB/2, resistivity. Name it with --erp-columns "your column=station".
   1 site, 6 columns
        site  resistivity  power  magnitude shape type   sfi
   Village_A          321    100        282     V   EC 1.365
   Written: sites.csv

Settings of the measures
------------------------

The settings are the same for all the files, so the sites stay comparable:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Option
     - Use
   * - ``--method``
     - ``watex1`` gives the profile parameters of watex 0.3, for a model that was trained with them.
   * - ``--n-layers``
     - Number of layers of the soundings. All the sites get the same number of columns.
   * - ``--search-depth``
     - Where the ``ohmic_area`` begins

.. code-block:: console

   $ watex collect sites.csv --ves "bagoue/soundings/*.csv" --n-layers 2 --search-depth 30
   4 sites, 5 columns
        site  resistivity_1  resistivity_2  thickness_1  ohmic_area  ohmic_ratio
   Village_A          102.4           7503         47.7        5518       0.1829
   Village_B          127.5           2085        19.04   1.614e+04       0.2206
   Village_C          295.9          94.41        0.917        6085       0.2425
   Village_D          113.8           3633        28.94        7635       0.1626
   Written: sites.csv

A model with two layers has three columns of layers for each site: two resistivities and one thickness. These soundings
were simulated with three layers, so two are not enough: Village_C has no resistive basement any more. Look at one sounding with :ref:`watex ves <cli-ves>` before you choose for all.

Options
-------

.. cli-options:: collect

The same in Python
------------------

.. code-block:: python

   import watex as wx

   surveys = {}
   for site in ("Village_A", "Village_B"):
       surveys[site] = [
           wx.ResistivityProfiling().fit(f"bagoue/profiles/{site}.csv"),
           wx.VerticalSounding().fit(f"bagoue/soundings/{site}.csv"),
       ]
   table = wx.collect_features(surveys)

Messages
--------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Message
     - What to do
   * - ``No file matches``
     - Check the folder. Keep the quotes around a name with a star.
   * - ``places.csv does not have Village_E``
     - The name of the file and the name in the table differ, perhaps by a space or a capital.

.. seealso::

   :ref:`cli-campaign` uses this table to choose where to drill. In Python, :ref:`guide-learning-surveys`
   explains the features.
