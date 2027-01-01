"""WATex: water exploration in Python.

Public names are loaded on first use, so ``import watex`` stays fast.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "2.4.0.dev0"

# Public name: submodule that defines it.
_PUBLIC = {
    "BlastRules": "blasting",
    "BlastSurroundings": "blasting",
    "BlastVibration": "blasting",
    "BlastZones": "blasting",
    "MapShift": "blasting",
    "PlantSites": "blasting",
    "blast_rules": "blasting",
    "load_places": "blasting",
    "load_relief": "blasting",
    "ERT": "geophysics.ert",
    "ERT3D": "interpretation",
    "IP3D": "interpretation",
    "VolumeSettings": "interpretation",
    "IP": "geophysics.ip",
    "ElectricalSurvey": "survey",
    "AdviceReview": "treatment",
    "DoseAdvisor": "treatment",
    "DoseCurve": "treatment",
    "DosePlan": "treatment",
    "JarTest": "treatment",
    "SensorCheck": "treatment",
    "Ground2D": "forward",
    "Ground3D": "forward",
    "KnownVolume": "mesh",
    "AssayControl": "boreholes",
    "Boreholes": "boreholes",
    "ContaminantFlux": "hydrology",
    "DataProcessor": "processing",
    "DataStatistics": "statistics",
    "Drillholes": "interpretation",
    "FieldEstimator": "statistics",
    "FluxBudget": "hydrology",
    "GapFiller": "hydrology",
    "GroundBlock": "interpretation",
    "GroundwaterClassifier": "learning",
    "GroundwaterExploration": "workflows",
    "GroundwaterRegressor": "learning",
    "GroupComparison": "statistics",
    "KnownZone": "geophysics.ert",
    "LabCheck": "water",
    "MADF": "geophysics.madf",
    "MXS": "learning",
    "OreEstimate": "interpretation",
    "Mesh2D": "mesh",
    "SIP": "geophysics.sip",
    "SPSection": "geophysics.sp",
    "SSIP": "geophysics.ssip",
    "SiteSurvey": "survey",
    "SeawaterMixing": "water",
    "SedimentFlux": "hydrology",
    "SedimentQuality": "hydrology",
    "SedimentRating": "hydrology",
    "SectionSettings": "geophysics.ert",
    "SelfPotential": "geophysics.sp",
    "SpectralGround2D": "forward",
    "HouseholdSurvey": "supply",
    "HydraulicSection": "hydrogeology",
    "InflowDepth": "hydrogeology",
    "PriorityIndex": "supply",
    "PumpingTest": "hydrogeology",
    "QuarryEstimate": "interpretation",
    "ResistivityMap": "geophysics.erp",
    "ResistivityProfiling": "geophysics.erp",
    "SpatialBlockKFold": "model_selection",
    "StepDrawdownTest": "hydrogeology",
    "Surrogate": "learning",
    "SupplyForecast": "supply",
    "SurveyFeatures": "pipeline",
    "SurveyPipeline": "pipeline",
    "TargetBodies": "interpretation",
    "TimeLapse3D": "interpretation",
    "TargetSection": "geophysics.target",
    "TimeLapse": "geophysics.ert",
    "WaterContent": "geophysics.moisture",
    "TurbidityCurve": "hydrology",
    "VerticalSounding": "geophysics.ves",
    "View3D": "interpretation",
    "check_plugin": "pipeline",
    "WaterPoints": "supply",
    "WaterQuality": "water",
    "WaterTrend": "supply",
    "ZoneWatch": "geophysics.ert",
    "cite": "api.registry",
    "collect_features": "learning",
    "flow_classes": "learning",
    "from_pygimli": "exchange",
    "from_simpeg": "exchange",
    "get_options": "api.options",
    "join_surveys": "processing",
    "make_borehole_survey": "survey",
    "make_survey": "survey",
    "join_sites": "survey",
    "make_site_survey": "survey",
    "option_context": "api.options",
    "permeability_classes": "learning",
    "plot_lines": "geophysics.ert",
    "season_temperature": "geophysics.ert",
    "plot_map": "plotting",
    "plot_profiles": "plotting",
    "apply_look": "plotting",
    "plot_soundings": "geophysics.ves",
    "read_boreholes": "io",
    "read_erp": "io",
    "read_ert": "io",
    "read_ert3d": "io",
    "read_ert3d_dates": "io",
    "write_ert": "io",
    "write_ert3d": "io",
    "read_ert_dates": "io",
    "read_flow_tests": "io",
    "read_gradient": "io",
    "read_syscal": "io",
    "MapGrid": "io",
    "earth_resistance": "forward",
    "export_map": "io",
    "make_block": "interpretation",
    "make_drillholes": "interpretation",
    "make_grid": "io",
    "read_geosoft": "io",
    "read_grid": "io",
    "read_map_links": "io",
    "read_shapes": "io",
    "read_waypoints": "io",
    "read_profiles": "io",
    "read_pumping": "io",
    "read_contaminants": "io",
    "read_jar_tests": "io",
    "read_plant": "io",
    "read_river": "io",
    "read_sip": "io",
    "read_sp": "io",
    "read_srs": "io",
    "read_soundings": "io",
    "read_ves": "io",
    "register_plugin": "pipeline",
    "read_water": "io",
    "read_water4all": "supply",
    "set_options": "api.options",
    "set_plot_style": "plotting",
    "show_methods": "api.registry",
    "show_plugins": "pipeline",
    "simulate_flow_tests": "hydrogeology",
    "TurbidityForecast": "treatment",
    "simulate_plant": "treatment",
    "specific_capacity": "hydrogeology",
    "to_pygimli": "exchange",
    "to_simpeg": "exchange",
    "validate_boreholes": "model_selection",
    "validate_in_time": "model_selection",
    "validate_spatially": "model_selection",
    "write_water4all": "supply",
}

# Subpackages available as ``wx.datasets`` without another import.
_SUBPACKAGES = (
    "datasets",
    "io",
    "petrophysics",
    "processing",
    "uncertainty",
)

__all__ = ["__version__", *_PUBLIC, *_SUBPACKAGES]


def __getattr__(name: str) -> Any:
    if name in _SUBPACKAGES:
        return importlib.import_module(f".{name}", __name__)
    if name not in _PUBLIC:
        from .compat.legacy import find_old_name

        return find_old_name(__name__, name)
    value = getattr(
        importlib.import_module(f".{_PUBLIC[name]}", __name__), name
    )
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
