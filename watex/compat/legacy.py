"""What becomes of each public name of WATex 0.3.

Five functions still work, with a warning and the numbers of 0.3.3.
The others raise :class:`~watex.exceptions.RemovedNameError`, whose
message says what to use now. This is the only module of a low layer
that points to the methods, and only when an old name is used.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..exceptions import RemovedNameError
from .aliases import make_alias

__all__ = ["KEPT", "REMOVED", "find_old_name"]

_PROFILE = "watex.ResistivityProfiling"


def power(p: Any) -> float:
    """Return the width of an anomaly, from its station positions."""
    import numpy as np

    return float(np.ptp(np.asarray(p, dtype=float)))


def magnitude(cz: Any) -> float:
    """Return the resistivity contrast of an anomaly."""
    import numpy as np

    return float(np.ptp(np.asarray(cz, dtype=float)))


def shape(cz: Any, s: int | None = None) -> str:
    """Return the shape of an anomaly.

    ``s`` is the index of the drilling station in ``cz``, by default
    its lowest resistivity.
    """
    import numpy as np

    from ..geophysics.erp import _watex1

    zone = np.asarray(cz, dtype=float)
    station = int(zone.argmin()) if s is None else int(s)
    return _watex1.anomaly_shape(zone, station)


def type_(erp: Any) -> str:
    """Return the type of an anomaly, from the whole profile."""
    import numpy as np

    from ..geophysics.erp import _watex1

    kind = _watex1.anomaly_type(np.asarray(erp, dtype=float))
    return "PC" if kind == "CP" else kind  # as 0.3 writes it


def sfi(
    cz: Any, p: Any = None, *, dipolelength: float = 10.0
) -> float:
    """Return the pseudo-fracturing index of an anomaly.

    It is NaN where 0.3 returned an empty array.
    """
    import numpy as np

    from ..geophysics.erp import _watex1

    zone = np.asarray(cz, dtype=float)
    if p is None:
        p = np.arange(len(zone)) * dipolelength
    return _watex1.pseudo_fracturing_index(
        zone, np.asarray(p, dtype=float), int(zone.argmin())
    )


KEPT: dict[str, Callable[..., Any]] = {
    func.__name__: make_alias(
        func, f"watex.{func.__name__}", f"{_PROFILE}().fit(...)"
    )
    for func in (power, magnitude, shape, type_, sfi)
}

_EM = (
    "The electromagnetic methods continue in pyCSAMT: "
    "https://github.com/earthai-tech/pycsamt"
)
_SKLEARN = "Use scikit-learn directly."
_LEARN = (
    "Use scikit-learn directly, or `watex.GroundwaterClassifier` and "
    "`watex.GroundwaterRegressor`, which prepare the data themselves."
)
_PANDAS = "Use pandas, NumPy or SciPy directly."
_FIGURE = "Use `plot()` of the fitted method, or matplotlib."
_LOGS = "Use `watex.MXS`, which finds the groups of layers in `fit`."
_GEOLOGY = "Nothing replaces it in 2.0."
_SITES = "Use `watex.SurveyFeatures` for the parameters of many sites."

# Advice: the names that it replaces, by the module of 0.3.
_GROUPS: dict[str, str] = {
    f"Use `{_PROFILE}`. Its results have new names, such as "
    "`station_` for `sves_`. `method='watex1'` gives the numbers "
    "of 0.3.": "ResistivityProfiling erpSmartDetector "
    "defineConductiveZone",
    "Use `watex.VerticalSounding`. `area_method='watex1'` gives the "
    "ohmic area of 0.3, in `ohmic_area_`.": "VerticalSounding "
    "ohmicArea vesDataOperator invertVES",
    "Use `watex.read_erp`.": "erpSelector",
    "Use `watex.read_ves`.": "vesSelector",
    "Use `watex.ResistivityProfiling().fit(...).plot()`.": (
        "plotAnomaly plot_profiling plot_sfi"
    ),
    "Use `watex.VerticalSounding().fit(...).plot()`.": (
        "plotOhmicArea plot_sounding"
    ),
    _SITES: "DCProfiling DCSounding DCMagic ERP ERPCollection "
    "GeoFeatures",
    "Use `watex.MXS`.": "MXS make_MXS_labels predict_NGA_labels",
    "Use `watex.permeability_classes`.": "classify_k",
    "Use `watex.flow_classes`.": "smart_label_classifier cattarget",
    _LOGS: "Hydrogeology AqGroup AqSection find_aquifer_groups "
    "find_similar_labels rename_labels_in select_base_stratum "
    "get_aquifer_section get_aquifer_sections get_unique_section "
    "get_compressed_vector get_xs_xr_splits get_sections_from_depth "
    "reduce_samples label_importance labels_validator",
    "Use `watex.datasets.load_hongliu`.": "load_hlogs load_mxs",
    "Use a function of `watex.datasets`, such as "
    "`load_bagoue()`.": "fetch_data DATASET",
    "Use `sklearn.datasets.load_iris`.": "load_iris",
    "Its coordinates and units were not consistent, so 2.0 does not "
    "include it.": "load_nlogs",
    "Use `watex.make_survey` and `watex.Ground2D` to simulate a "
    "line, or `watex.datasets.load_gbalo()` for a real one.": (
        "make_erp"
    ),
    "Use `watex.forward.LayeredEarth` to simulate a sounding, or "
    "`watex.datasets.load_boundiali()` for a real one.": "make_ves",
    "Use `watex.read_erp`, `watex.read_ves` or `pandas.read_csv`.": (
        "read_data"
    ),
    "Import scikit-learn directly, with `import sklearn`.": (
        "sklearn"
    ),
    "Use `watex.__version__`.": "show_versions",
    _EM: "EM EMAP MT TPlot filter_noises drop_frequencies fittensor "
    "get2dtensor get_full_frequency get_strike get_profile_angle "
    "load_edis load_huayuan qc plot_confidence_in plot_skew "
    "plot_strike plot_tensors plot_tensors2 rhoa2z z2rhoa rhophi2z "
    "torres_verdin_filter adaptive_moving_average moving_average "
    "butterworth_filter scaley plot_l_curve",
    _LEARN: "selectfeatures naive_imputer naive_scaler "
    "make_naive_pipe bi_selector getGlobalScore split_train_test "
    "correlatedfeatures findCatandNumFeatures evalModel "
    "linkage_matrix select_feature_importances get_target "
    "random_selector random_sampling normalizer bin_counting "
    "check_flow_objectivity BaseSteps default_pipeline "
    "default_preparation base_transform Preprocessing Processing "
    "BaseModel FeatureInspection BaseEvaluation GridSearch "
    "GridSearchMultiple get_best_kPCA_params get_scorers "
    "getGlobalScores getSplitBestScores displayCVTables "
    "displayFineTunedResults displayModelMaxDetails "
    "naive_evaluation pModels",
    _SKLEARN: "nPCA kPCA LLE iPCA get_component_with_most_variance "
    "plot_projection find_features_importances extract_pca "
    "decision_region feature_transformation total_variance_ratio "
    "linear_discriminant_analysis LW_score shrunk_cov_score "
    "compute_scores pcavsfa make_scedastic_data "
    "plot_learning_curves plot_confusion_matrices "
    "plot_yb_confusion_matrix plot_roc_curves plot_silhouette "
    "plot_regularization_path plot_sbs_feature_selection "
    "plot_rf_feature_importances plot_pca_components "
    "plot_mlxtend_heatmap plot_mlxtend_matrix plot_cost_vs_epochs "
    "plot_elbow plot_clusters plot_naive_dendrogram",
    _FIGURE: "pobj biPlot EvalPlot QuickPlot ExPlot viewtemplate "
    "plotLearningInspection plotLearningInspections plotSilhouette "
    "plotDendrogram plotDendroheat plotProjection plotModel "
    "plot_reg_scoring plot_matshow plot_model_scores plot2d "
    "plot_logging plot_voronoi",
    _PANDAS: "to_numeric_dtypes cleaner remove_outliers savejob "
    "replace_data reshape resampling interpolate1d interpolate2d "
    "interpolate_grid smooth1d smoothing twinning storeOrwritehdf5 "
    "scalePosition makeCoords projection_validator get_distance "
    "get_bearing get_azimuth",
    _GEOLOGY: "Geology Structures Structural Borehole GeoStrataModel "
    "DSBorehole DSBoreholes DSDrill Logging plot_stratalog "
    "smart_thickness_ranker build_random_thickness",
}

REMOVED: dict[str, str] = {
    name: advice
    for advice, names in _GROUPS.items()
    for name in names.split()
}


def find_old_name(module: str, name: str) -> Any:
    """Return an old function, or say what replaces an old name.

    Parameters
    ----------
    module : str
        Where the name was looked for, such as ``"watex.utils"``.
    name : str
        The name.

    Raises
    ------
    RemovedNameError
        If 0.3 had this name and 2.0 does not.
    AttributeError
        If no version had it, as Python does.
    """
    if name in KEPT:
        return KEPT[name]
    if name in REMOVED:
        raise RemovedNameError(
            f"`{name}` is a name of WATex 0.3. {REMOVED[name]} "
            "To keep a script of 0.3 as it is, install "
            "`watex==0.3.3` in another environment."
        )
    raise AttributeError(
        f"module {module!r} has no attribute {name!r}"
    )
