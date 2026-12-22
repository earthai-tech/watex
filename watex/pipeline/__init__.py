"""Chain steps from field files to a model, with plug-ins.

A plug-in is a method or a step that another package adds to WATex.
"""

from ._checks import check_plugin
from ._features import SurveyFeatures
from ._plugins import register_plugin, show_plugins
from ._survey import SurveyPipeline

__all__ = [
    "SurveyFeatures",
    "SurveyPipeline",
    "check_plugin",
    "register_plugin",
    "show_plugins",
]
