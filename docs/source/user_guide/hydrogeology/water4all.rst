.. _guide-water4all:

Water supply: Exchange with WATER4ALL-Africa
============================================

`WATER4ALL-Africa <https://www.water4all-africa.org/>`__ is an open platform for the water points of Africa.
WATex prepares files that it accepts, and reads those that it gives. The boreholes of this page are invented.

File for the platform
---------------------

The platform has its own names and units, such as ``transmissivity_m2_day``. Give your table with the names of WATex, and
:func:`~watex.write_water4all` changes them:

.. code-block:: pycon

   >>> import tempfile
   >>> from pathlib import Path
   >>> import pandas as pd
   >>> import watex as wx
   >>> wells = pd.DataFrame(
   ...     {
   ...         "site": ["F1", "F2"],
   ...         "longitude": [-6.4823, -6.5140],
   ...         "latitude": [9.5237, 9.6102],
   ...         "depth": [62, 55],
   ...         "static_level": [10.5, 8.0],
   ...         "flow": [5.8, 2.1],
   ...         "status": ["functional", "seasonal"],
   ...         "owner_phone": ["0102030405", None],
   ...     }
   ... )
   >>> home = tempfile.TemporaryDirectory()
   >>> path = Path(home.name) / "wells.csv"
   >>> file = wx.write_water4all(wells, path, country="CI")
   >>> file.columns.tolist()
   ['external_id', 'country_code', 'water_point_type', 'operational_status', 'longitude', 'latitude', 'total_depth_m', 'static_water_level_m_bgl', 'discharge_m3_h']
   >>> file.attrs["log"]
   ['Columns that were left out: owner_phone.']

Only the columns that the platform knows are written. The telephone number stayed out, as any name or address would. The
description of the rocks, ``lithology``, is free text: read it yourself before you share it.

Nothing is sent. Add the file on the website, where a person checks it before it is published.

Results of the surveys
----------------------

``results`` writes what WATex found, for each borehole. The units are changed for you:

.. code-block:: pycon

   >>> field = pd.DataFrame(
   ...     {
   ...         "time": [1, 3, 10, 30, 100, 300, 600],
   ...         "drawdown": [2.0, 2.7, 3.4, 4.1, 4.8, 5.4, 5.8],
   ...     }
   ... )
   >>> test = wx.PumpingTest(method="cooper_jacob")
   >>> test = test.fit(field, pumping_rate=5.8)
   >>> lab = pd.DataFrame({"site": ["F1"], "pH": [6.8], "EC": [320]})
   >>> water = wx.WaterQuality().fit(lab)
   >>> file = wx.write_water4all(
   ...     wells, path, country="CI", results={"F1": [test, water]}
   ... )
   >>> names = ["transmissivity_m2_day", "specific_capacity_m3_h_m", "ph"]
   >>> file.set_index("external_id")[names]
                transmissivity_m2_day  specific_capacity_m3_h_m   ph
   external_id
   F1                            18.9                       1.0  6.8
   F2                             NaN                       NaN  NaN

An empty cell is a value that nobody measured. A :class:`~watex.VerticalSounding` gives the depth and the resistivity of
the rock in the same way.

Control of the values
---------------------

The platform refuses impossible values, so WATex finds them first:

.. code-block:: pycon

   >>> from watex.exceptions import WatexError
   >>> wrong = wells.assign(pump_depth=[70, 40])
   >>> try:
   ...     wx.write_water4all(wrong, country="CI")
   ... except WatexError as error:
   ...     print(error)
   `pump_installation_depth_m` is deeper than `total_depth_m` for 'F1'.

The same is done for places, screens, water levels, pH, codes and dates. Dates begin with the year, such as
``2026-12-22``, because 03/02 is not the same day in every country.

For a long list, :class:`~watex.WaterPoints` shows all the problems at once, and what to do: see :ref:`guide-water-points`.

Precision of the places
-----------------------

The exact place of a borehole can be private. ``coordinates`` rounds it in the file:

.. code-block:: pycon

   >>> file = wx.write_water4all(
   ...     wells, path, country="CI", coordinates="1 km"
   ... )
   >>> file[["longitude", "latitude"]].to_numpy().tolist()
   [[-6.48, 9.52], [-6.51, 9.61]]

The platform keeps exact places private and rounds the public ones itself. Use this option for a file that you share in
another way.

Data from the platform
----------------------

:func:`~watex.read_water4all` gives back the names and units of WATex, from a ``.csv`` or ``.geojson`` file:

.. code-block:: pycon

   >>> points = wx.read_water4all(path)
   >>> points[["site", "type", "status", "depth", "flow"]]
     site      type      status  depth  flow
   0   F1  borehole  functional   62.0   5.8
   1   F2  borehole    seasonal   55.0   2.1
   >>> home.cleanup()

It also reads the public map, with an address that ends with ``/api/public/water-points``. Add ``?country=CI`` for one
country. On 25 December 2026 the website answered in the expected form, but it had no public point yet, and WATex says so. The points themselves were
tested with an answer written by hand:

.. code-block:: python

   points = wx.read_water4all(
       "https://www.water4all-africa.org/api/public/water-points?country=CI"
   )

The public places can be rounded to 1 or 5 km. They help to see a region, never to choose a drilling point.

Example of a project
--------------------

`ANTICIP-EAU-CI <https://www.water4all-africa.org/en/projects/anticip-eau-ci>`__ is a research project on this platform. It wants to see a lack of water before it comes, first in Songon, Yamoussoukro and Téhini, in
Côte d'Ivoire. It has the same steps as many projects on rural water, and :ref:`guide-supply-steps` gives a tool for each one. None of the numbers of
this guide is a result of the project.

Names and units
---------------

.. list-table::
   :header-rows: 1
   :widths: 30 26 44

   * - WATex
     - Unit in WATex
     - Platform
   * - ``site``
     -
     - ``external_id``
   * - ``type``, ``status``
     -
     - ``water_point_type``, ``operational_status``
   * - ``depth``
     - m
     - ``total_depth_m``
   * - ``screen_top``, ``screen_bottom``
     - m
     - ``screen_top_m``, ``screen_bottom_m``
   * - ``pump_depth``
     - m
     - ``pump_installation_depth_m``
   * - ``static_level``, ``dynamic_level``
     - m under the ground
     - ``static_water_level_m_bgl``, ``dynamic_water_level_m_bgl``
   * - ``flow``
     - m3/h
     - ``discharge_m3_h``
   * - ``transmissivity``
     - m2/s
     - ``transmissivity_m2_day``
   * - ``conductivity``
     - µS/cm
     - ``ec_us_cm``
   * - ``rock_depth``
     - m
     - ``geoelectric_depth_to_bedrock_m``

.. seealso::

   :ref:`guide-supply` for the needs of the villages, and the reference of :func:`~watex.write_water4all` for all the
   columns.
