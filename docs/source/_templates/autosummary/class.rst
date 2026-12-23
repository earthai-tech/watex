{{ objname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}

{%- set hidden = ["__init__", "get_metadata_routing", "get_params", "set_params", "set_output", "set_fit_request", "set_score_request", "set_predict_request", "set_split_request", "set_transform_request", "get_feature_names_out", "score"] %}
{%- set shown = methods | reject("in", hidden) | list %}
{%- if shown %}

   .. rubric:: Methods

{%- for item in shown %}

   .. automethod:: {{ item }}
{%- endfor %}
{%- endif %}
