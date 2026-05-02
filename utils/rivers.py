"""River metadata: group assignments, name mappings, channel patterns, colors."""

import seaborn as sns

# Coded name -> real name mapping (from alluvial_ridges/old/river_name_mapping.csv)
NAME_MAP = {
    "ANJOBONY": "ANJOBONY",
    "ARG_LAKE_2": "UTIS",
    "B14_2": "BENI",
    "BEMARIVO": "BEMARIVO",
    "COLOMBIA_2011_2": "CAUCA",
    "LILONGWE": "LILONGWE",
    "MANGOKY": "MANGOKY",
    "MUSA": "MUSA",
    "RUVU_2": "RUVU_2",
    "TURKWEL": "TURKWEL",
    "V7_2": "V7_2",
    "V11_2": "SARARE",
    "VENEZ_2022_N": "CHAMA",
    "VENEZ_2023": "ZULIA",
}

# Reverse map: real name -> coded name
NAME_MAP_INV = {v: k for k, v in NAME_MAP.items()}

# Geomorphic setting per *coded* river name
_RIVER_GROUPS_CODED = {
    "ARG_LAKE_2": "Alluvial Plain",
    "COLOMBIA_2011_2": "Fan",
    "BEMARIVO": "Fan",
    "MANGOKY": "Delta",
    "MUSA": "Alluvial Plain",
    "B14_2": "Alluvial Plain",
    "VENEZ_2022_N": "Alluvial Plain",
    "VENEZ_2023": "Alluvial Plain",
    "ANJOBONY": "Fan",
    "RUVU_2": "Alluvial Plain",
    "V7_2": "Alluvial Plain",
    "V11_2": "Alluvial Plain",
    "LILONGWE": "Delta",
    "TURKWEL": "Delta",
    # New SA rivers (JeongYeon/Doug batch, merged reaches)
    "JAVARI": "Alluvial Plain",
    "JAVARI_2": "Alluvial Plain",
    "JURUA": "Alluvial Plain",
    "JUTAI": "Alluvial Plain",
    "TARAUACA_2": "Alluvial Plain",
    "TARAUACA_3": "Alluvial Plain",
    "PURUS": "Alluvial Plain",
    "UCAYALI_2": "Fan",
    "BENI_2": "Fan",
    "MAMORE": "Alluvial Plain",
    "MAMORE_3": "Alluvial Plain",
}
# Expand to also accept real names
RIVER_GROUPS = dict(_RIVER_GROUPS_CODED)
for coded, real in NAME_MAP.items():
    if real not in RIVER_GROUPS and coded in _RIVER_GROUPS_CODED:
        RIVER_GROUPS[real] = _RIVER_GROUPS_CODED[coded]

# Channel pattern classification per coded river name
_CHANNEL_PATTERNS_CODED = {
    "ARG_LAKE_2": "Meandering",
    "COLOMBIA_2011_2": "Transitional",
    "BEMARIVO": "Braided",
    "MANGOKY": "Braided",
    "MUSA": "Meandering",
    "B14_2": "Meandering",
    "VENEZ_2022_N": "Transitional",
    "VENEZ_2023": "Meandering",
    "ANJOBONY": "Braided",
    "RUVU_2": "Meandering",
    "V7_2": "Meandering",
    "V11_2": "Meandering",
    "LILONGWE": "Braided",
    "TURKWEL": "Transitional",
    # New SA rivers (merged reaches)
    "JAVARI": "Meandering",
    "JAVARI_2": "Meandering",
    "JURUA": "Meandering",
    "JUTAI": "Meandering",
    "TARAUACA_2": "Meandering",
    "TARAUACA_3": "Meandering",
    "PURUS": "Meandering",
    "UCAYALI_2": "Transitional",
    "BENI_2": "Meandering",
    "MAMORE": "Meandering",
    "MAMORE_3": "Meandering",
}
# Expand to also accept real names
CHANNEL_PATTERNS = dict(_CHANNEL_PATTERNS_CODED)
for coded, real in NAME_MAP.items():
    if real not in CHANNEL_PATTERNS and coded in _CHANNEL_PATTERNS_CODED:
        CHANNEL_PATTERNS[real] = _CHANNEL_PATTERNS_CODED[coded]

# Display names for publication figures
RIVER_DISPLAY_NAMES = {
    "BEMARIVO": "Bemarivo R.",
    "MANGOKY": "Mangoky R.",
    "VENEZ_2023": "Río Zulia",
}

# Default list of the 14 original coded river names
CODED_RIVERS = list(RIVER_GROUPS.keys())


def setting_colors():
    """Return a dict mapping geomorphic setting to colour."""
    pal = sns.color_palette("tab10", n_colors=3)
    return {
        "Alluvial Plain": pal[0],
        "Fan": pal[1],
        "Delta": pal[2],
    }
