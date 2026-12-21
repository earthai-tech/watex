"""Parameter descriptions written once and reused in docstrings.

Use them with :func:`watex.decorators.with_docs`.
"""

from __future__ import annotations

__all__ = ["SHARED_DOCS"]

SHARED_DOCS: dict[str, str] = {
    "data_survey": """
        data : str, path-like or DataFrame
            Field data, or the path of a CSV or Excel file.
        """,
    "columns": """
        columns : dict, optional
            Your column names and the WATex names, for example
            ``{"rho": "resistivity"}``. Common names are found
            automatically.
        """,
    "sheet": """
        sheet : str or int, optional
            Name or position of the Excel sheet. The first one by
            default.
        """,
    "random_state": """
        random_state : int, RandomState instance or None, default=None
            Fix it to get the same result at each run.
        """,
    "ax": """
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.
        """,
}
