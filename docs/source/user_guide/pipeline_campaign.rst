.. _guide-pipeline-campaign:

Pipelines: from a folder of files to one table
==============================================

A campaign ends with a folder: one profile and one sounding for each village, named by hand, and
always one file with a mistake. This page reads the whole folder, finds the bad file, and makes the table that a
model needs.

Name the files in one way
-------------------------

Take a simple rule and keep it from the first day: the site, then the method. Here a small folder is
made with the lines of Gbalo, and a fourth site has a wrong value on purpose:

.. code-block:: pycon

   >>> import tempfile
   >>> from pathlib import Path
   >>> import watex as wx
   >>> folder = Path(tempfile.mkdtemp())
   >>> for number in (1, 2, 3):
   ...     profile = wx.datasets.load_gbalo(line=number)
   ...     sounding = wx.datasets.load_gbalo("ves", sounding=f"SE{number}")
   ...     profile.to_csv(folder / f"V{number}_erp.csv", index=False)
   ...     sounding.to_csv(folder / f"V{number}_ves.csv", index=False)
   >>> bad = "station,resistivity\n0,100\n10,-50\n20,80\n30,90\n40,70\n"
   >>> _ = (folder / "V4_erp.csv").write_text(bad)

The names then give the sites and the methods:

.. code-block:: pycon

   >>> files = {}
   >>> for file in sorted(folder.glob("*.csv")):
   ...     site, method = file.stem.split("_")
   ...     files.setdefault(site, {})[method] = file
   >>> for site, surveys in files.items():
   ...     print(site, list(surveys))
   V1 ['erp', 'ves']
   V2 ['erp', 'ves']
   V3 ['erp', 'ves']
   V4 ['erp']

V4 has no sounding. This is not an error: a site can lack a survey.

Find the bad file
-----------------

By default, WATex stops at the first file that it cannot use, and names it:

.. code-block:: pycon

   >>> wx.SurveyFeatures().fit_transform(files)
   Traceback (most recent call last):
       ...
   watex.exceptions.SurveyError: Site 'V4', 'erp': `resistivity` has 1 value(s) that are zero or negative. The first one is -50, at row 2. Use on_error='skip' to go on without the surveys that fail.

Open the field notebook and correct the value in the file. When the notebook is far away, go on without this survey, and
keep the message:

.. code-block:: pycon

   >>> import warnings
   >>> features = wx.SurveyFeatures(on_error="skip")
   >>> with warnings.catch_warnings(record=True) as caught:
   ...     warnings.simplefilter("always")
   ...     table = features.fit_transform(files)
   >>> print(caught[0].message)
   1 survey(s) were left out. Site 'V4', 'erp': `resistivity` has 1 value(s) that are zero or negative. The first one is -50, at row 2.
   >>> columns = ["power", "magnitude", "shape", "ohmic_ratio"]
   >>> table[columns].round(2)
       power  magnitude shape  ohmic_ratio
   V1   50.0      442.0     C         0.07
   V2   40.0     1130.0     V         0.29
   V3   40.0     1130.0     V         0.37
   V4    NaN        NaN   NaN          NaN

The site stays in the table with empty cells, so nobody forgets it.

.. warning::

   Do not replace a wrong value by its opposite or by the mean of its neighbours only to make the file pass. A
   negative resistivity often means a cable that was connected the wrong way, and then the values
   beside it are doubtful too.

Correct all the lines in the same way
-------------------------------------

If every profile needs the same correction, write it once and give it to the column:

.. code-block:: pycon

   >>> def cut_peaks(profile):
   ...     profile["resistivity"] = profile["resistivity"].clip(upper=1500)
   ...     return profile
   >>> cleaned = wx.SurveyFeatures(
   ...     {"erp": wx.SurveyPipeline([cut_peaks, "erp"]), "ves": "ves"}
   ... )
   >>> good = {site: files[site] for site in ("V1", "V2", "V3")}
   >>> after = cleaned.fit_transform(good)
   >>> after["magnitude"] - table["magnitude"][:3]
   V1    -43.0
   V2   -430.0
   V3   -130.0
   Name: magnitude, dtype: float64

Compare the two tables, as here, before you keep the correction. A difference shows the sites that it changed.

Keep the table
--------------

Measure the surveys once and save the result, with the flow of the boreholes when they are drilled:

.. code-block:: pycon

   >>> table.to_csv(folder / "features.csv", index_label="site")

This table is the input of :ref:`guide-learning` and of :ref:`guide-exploration`. Put the function that cleans, the version of
WATex and the folder of files beside it. Another person can then make the same table in a year.
