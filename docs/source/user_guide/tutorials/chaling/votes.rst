.. _tutorial-chaling-votes:

Unusual points by vote
======================

The paper on this site does not start from the inversion. It asks three methods of machine learning which measurements are unusual, and keeps
those with at least two votes. The authors call it MADF, the multifaceted anomaly detection framework. This page writes a short version of it with
scikit-learn, and looks at what it finds.

Features
--------

Each measurement has its resistivity, and its difference with its neighbor on the left and with the one above:

.. code-block:: pycon

   >>> import numpy as np
   >>> import pandas as pd
   >>> import watex as wx
   >>> from sklearn.ensemble import IsolationForest
   >>> from sklearn.neighbors import LocalOutlierFactor
   >>> from sklearn.preprocessing import MinMaxScaler
   >>> from sklearn.svm import OneClassSVM
   >>> def features(ert):
   ...     """Resistivity and its changes, for each measurement."""
   ...     table = ert.survey_.pseudo_position().round(2)
   ...     table["log"] = np.log(ert.measured_)
   ...     table = table.sort_values(["depth", "x"])
   ...     left = table.groupby("depth")["log"].diff()
   ...     above = table.sort_values(["x", "depth"])
   ...     above = above.groupby("x")["log"].diff()
   ...     table["sideways"], table["down"] = left, above
   ...     return table.fillna(0).sort_index()

Votes
-----

.. code-block:: pycon

   >>> def vote(ert):
   ...     """Measurements that two methods of three find unusual."""
   ...     data = features(ert)[["log", "sideways", "down"]]
   ...     data = MinMaxScaler().fit_transform(data)
   ...     methods = [
   ...         IsolationForest(contamination=0.1, random_state=0),
   ...         OneClassSVM(nu=0.1),
   ...         LocalOutlierFactor(contamination=0.05),
   ...     ]
   ...     votes = [m.fit_predict(data) == -1 for m in methods]
   ...     return np.sum(votes, axis=0) >= 2
   >>> rows = {}
   >>> for file in ("1020", "2010", "3010"):
   ...     ert = wx.ERT(max_iter=20).fit(f"{file}_RES2D.dat")
   ...     unusual, doubtful = vote(ert), ert.weight_ < 0.5
   ...     rows[f"G{file}"] = {
   ...         "unusual (%)": round(100 * unusual.mean(), 1),
   ...         "doubtful (%)": round(100 * doubtful.mean(), 1),
   ...         "unusual and doubtful (%)": round(
   ...             100 * doubtful[unusual].mean()
   ...         ),
   ...     }
   >>> print(pd.DataFrame(rows).T.to_string())
          unusual (%)  doubtful (%)  unusual and doubtful (%)
   G1020          8.3          14.9                      60.0
   G2010          8.8           6.0                      44.0
   G3010          8.8           1.2                       6.0

*Doubtful* are the measurements that the inversion could not explain, and gave less weight. The last column is the part of the unusual points that are
doubtful too.

.. figure:: /images/tutorials/chaling/votes.png
   :alt: Measurements of G1020 and G3010 with the unusual ones circled.
   :align: center
   :width: 100%

   The measurements at their place and usual depth. Circles: unusual by vote. Crosses: doubtful for the inversion.

How to use it
-------------

- **On the noisy lines**, about half of the unusual points are bad measurements. The vote is a good tool to clean a file, but these points are not leaks.
- **On the clean line**, almost none is bad. They mark real contrasts: the edge of the landfill, and shallow changes in the waste.

A vote has no idea of depth or of geology. It says *look here*, and the section says what is there. Our version is simpler than that of the paper, which also tunes the three methods
for each line, so the points are not the same. The paper checks the result with
an excavation on G2010, which :doc:`excavation` compares with this study.

Next: :doc:`proposal`.
