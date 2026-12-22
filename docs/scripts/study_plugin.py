"""A method and a step to copy in your own package.

In the pyproject.toml of the package:

    [project.entry-points."watex.methods"]
    roughness = "my_package:Roughness"

    [project.entry-points."watex.steps"]
    limit = "my_package:Limit"

Run this file to test both.
"""

import numpy as np
from sklearn.base import BaseEstimator

import watex as wx
from watex.base import BaseSurveyModel
from watex.exceptions import SurveyError
from watex.io import read_erp


class Roughness(BaseSurveyModel):
    """Measure how much a profile changes along the line.

    Parameters
    ----------
    lag : int, default=1
        Number of stations between the two values compared.

    Attributes
    ----------
    roughness_ : float
        Usual change of the logarithm of the resistivity.
    """

    _kind = "Roughness of a profile"
    _results = {"roughness": ""}
    _reader = staticmethod(read_erp)

    def __init__(self, *, lag=1):
        self.lag = lag

    def fit(self, data):
        """Measure the roughness."""
        self.data_ = read_erp(data)
        values = np.log(self.data_["resistivity"].to_numpy())
        if len(values) <= self.lag:
            raise SurveyError("The profile is too short.")
        steps = values[self.lag :] - values[: -self.lag]
        self.roughness_ = float(np.sqrt(np.mean(steps**2)))
        return self._finish(list(self.data_.attrs["log"]))


class Limit(BaseEstimator):
    """Cut the values of a profile above a limit."""

    def __init__(self, highest=1500):
        self.highest = highest

    def fit(self, profile, y=None):
        """Nothing to learn."""
        return self

    def transform(self, profile):
        """Return the profile without its highest values."""
        rho = profile["resistivity"].clip(upper=self.highest)
        return profile.assign(resistivity=rho)


def test_plugins():
    """Both follow the rules, and work together."""
    line = wx.datasets.load_gbalo(line=3)
    wx.check_plugin(Roughness, line)
    wx.check_plugin(Limit, line)
    rough = wx.SurveyPipeline([Limit(1000), Roughness()]).fit(line)
    assert rough.roughness_ < Roughness().fit(line).roughness_


if __name__ == "__main__":
    test_plugins()
    print("The method and the step follow the rules of WATex.")
