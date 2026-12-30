.. _tutorial-bagoue-prediction:

Prediction of the flow
======================

This page builds the model of the paper, a support vector machine (SVM), measures it honestly, and prepares the model that will rank the points of Gbalo.
The method is explained in :ref:`the chapter on learning <guide-learning>`.

Model of the paper
------------------

The paper predicts the class of flow from eight columns:

.. code-block:: pycon

   >>> import warnings
   >>> import watex as wx
   >>> from sklearn.model_selection import StratifiedKFold, cross_val_score
   >>> known = wx.datasets.load_bagoue()
   >>> classes = wx.flow_classes(known["flow"])
   >>> survey = ["power", "magnitude", "shape", "type", "geology"]
   >>> doubtful = ["sfi", "ohmic_area"]
   >>> svm = wx.GroundwaterClassifier("svm")
   >>> folds = StratifiedKFold(5, shuffle=True, random_state=0)
   >>> def accuracy(columns, target):
   ...     """Share of the hidden boreholes in the right class."""
   ...     with warnings.catch_warnings():
   ...         warnings.simplefilter("ignore")
   ...         scores = cross_val_score(svm, known[columns], target, cv=folds)
   ...     return round(float(scores.mean()), 2)
   >>> eight = [*survey, *doubtful, "lwi"]
   >>> accuracy(eight, classes), accuracy(eight, known["flow"] > 1)
   (0.79, 0.86)

``cross_val_score`` hides one fifth of the boreholes, learns from the others, and starts again five times. The model finds the right class of 79 percent of the
hidden boreholes, and says correctly if a borehole passes 1 m3/h for 86 percent. The paper reports 77 and 83 percent with its first models, on its own split of the data. The
result is reproduced.

Model for a new site
--------------------

These scores cannot be used at Gbalo. ``lwi`` is measured during the drilling, so a new site has none. And ``sfi`` and
``ohmic_area`` hold :ref:`the zeros that give the answer <tutorial-bagoue-boreholes>`. Without them:

.. code-block:: pycon

   >>> accuracy(survey, classes), accuracy(survey, known["flow"] > 1)
   (0.61, 0.8)

.. figure:: /images/tutorials/bagoue/confusion.png
   :alt: Two tables of true classes against predicted classes.
   :align: center
   :width: 100%

   Each row is a true class, and each column a predicted one, in percent of the row. Left: with the eight columns. Right: with the five that are known before the drilling. The first row is the
   dry boreholes: 89 percent are found on the left, and 36 percent on the right.

With four classes, the score falls from 79 to 61 percent, and the figure says where: most dry boreholes were found thanks to the zeros. With two classes, it falls only
from 86 to 80 percent. So the survey can answer "will it pass 1 m3/h?", and not "will it be completely dry?". This is the question that we ask for Gbalo.

.. figure:: /_static/home/place-bagoue-check.webp
   :alt: 431 circles, one for each borehole, in two groups: less or more than 1 m3/h. The 87 wrong answers are empty.
   :align: center
   :width: 85%

   Each circle is a borehole that the model did not see. The flow measured in the boreholes agrees with 344 answers of 431, which is 8 of 10.

A simple guess, always the most frequent answer, is right for half of the boreholes. The survey is worth its cost.

Flow with an interval
---------------------

For the choice of a point, a flow with its interval is better than a class. :class:`~watex.GroundwaterExploration` gives both the flow and the chance to pass the minimum:

.. code-block:: pycon

   >>> study = wx.GroundwaterExploration(
   ...     features=survey, minimum_flow=1.0, random_state=0
   ... ).fit(known)
   >>> print(study.summary())
   Groundwater exploration
     n_boreholes     431
     score           0.887
     real_coverage   0.9142
     interval_width  1.898
     (note: Column 'borehole' was read as 'site'. The model was tested in areas of 16.1 km.)
   >>> study.validation_.round(2)
                 score  spread
   simple guess  -0.03    0.05
   random sites   0.87    0.02
   new areas      0.89    0.03

.. figure:: /images/tutorials/bagoue/quality.png
   :alt: Predicted flow against measured flow for hidden boreholes.
   :align: center
   :width: 70%

   Each point is a borehole, predicted while it was hidden. On the line, the prediction is right.

The model explains almost 90 percent of the differences of flow at hidden boreholes, and its intervals hold the true flow nine times out of ten, as asked. The line ``new areas`` normally hides whole
areas. Here the positions are not the real ones, so do not read it as a proof for another region.

.. warning::

   This score is unusually good for a prediction of flow. In most studies of hard rock, a profile alone explains far less. Before you use the model in your own
   region, test it on at least 20 of your boreholes.

Next: :ref:`the points to drill at Gbalo <tutorial-bagoue-drilling>`.
