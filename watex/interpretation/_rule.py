"""The rule of the rock depth. Do not edit it by hand.

Written by ``docs/scripts/learn_rock_top.py``.
"""

from ._rock_top import Rule

RULE = Rule(
    weights=(
        0.0478,
        -0.4859,
        0.6601,
        0.0326,
        -0.0753,
        -0.0714,
        0.1193,
        -0.1053,
    ),
    low=(
        1.0,
        -0.3519,
        0.0874,
        -0.8856,
        1.4829,
        0.2399,
        -1.9184,
        0.0,
    ),
    high=(
        1.0,
        -0.1005,
        0.3852,
        0.1184,
        4.9194,
        2.3946,
        -0.1315,
        1.0,
    ),
    common=0.06,
    local=0.13,
    reach=1.6,
    between=10,
)
