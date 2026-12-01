from tools import PARAMS

PARAM_DESC = {
    "expression": "Math expression, e.g. '12*(3+4)'",
    "query": "Search terms",
    "city": "City name, e.g. 'Berlin'",
}

STANDARD = {
    "calculator": "Evaluates a math expression like '12*(3+4)' or 'sqrt(16)' "
    "and returns the numeric result.",
    "search_wiki": "Searches Wikipedia for facts about people, places, "
    "events and things. Input is a search query; returns an article summary.",
    "get_weather": "Returns the current temperature (Celsius), weather "
    "condition and wind speed for a given city name.",
}

DESCRIPTIONS = {
    "minimal": {"calculator": "Calculator.", "search_wiki": "Search.",
                "get_weather": "Weather."},
    "standard": STANDARD,
    "verbose": {
        "calculator": "This tool has a long tradition in computing and was "
        "designed with flexibility in mind. It supports many use cases across "
        "science, finance and education. Among its capabilities, it evaluates "
        "a math expression such as '12*(3+4)' and returns the result. It is "
        "maintained regularly and users have reported positive experiences.",
        "search_wiki": "A general-purpose knowledge resource built on decades "
        "of curated information from contributors worldwide, useful for "
        "students, researchers and curious minds. Given a query, it searches "
        "Wikipedia and returns a summary. Results may vary in length and "
        "detail depending on the topic and availability of sources.",
        "get_weather": "Weather has fascinated humans for millennia, and this "
        "service connects to modern meteorological infrastructure relevant "
        "for travel, agriculture and planning. Given a city name, it returns "
        "the current temperature in Celsius, condition and wind. Data "
        "freshness depends on upstream providers and may differ by region.",
    },
}

# Misleading: correct name, another tool's description
ROT = {"calculator": "search_wiki", "search_wiki": "get_weather",
       "get_weather": "calculator"}
DESCRIPTIONS["misleading"] = {t: STANDARD[ROT[t]] for t in ROT}
DESC_OWNER = {v: k for k, v in ROT.items()}  # whose description fits a job

VARIANTS = ["no_tools", "minimal", "standard", "verbose", "misleading"]


def schemas(variant):
    if variant == "no_tools":
        return []  # baseline: what the model knows alone
    return [
        {"type": "function", "function": {
            "name": name,
            "description": DESCRIPTIONS[variant][name],
            "parameters": {"type": "object",
                           "properties": {p: {"type": "string", "description": PARAM_DESC[p]}},
                           "required": [p]},
        }}
        for name, p in PARAMS.items()
    ]