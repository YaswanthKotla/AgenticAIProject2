import json
import math
import os
from urllib.parse import quote

import requests

HEADERS = {"User-Agent": "AgenticAIProject2"}
CACHE_FILE = "cache.json"
CACHE = json.load(open(CACHE_FILE)) if os.path.exists(CACHE_FILE) else {}


def save_cache():
    with open(CACHE_FILE, "w") as f:
        json.dump(CACHE, f, indent=1)


def cached(fn):
    def wrap(arg):
        key = f"{fn.__name__}::{str(arg).lower().strip()}"
        if key not in CACHE:
            CACHE[key] = fn(arg)  # only reached on success
            save_cache()
        return CACHE[key]

    wrap.__name__ = fn.__name__
    return wrap


# ---------- calculator (local) ----------
MATH = {k: getattr(math, k) for k in ("sqrt", "log", "exp", "pi", "e")}
MATH.update({"abs": abs, "round": round, "min": min, "max": max})


def calculator(expression: str) -> str:
    expr = expression.replace("^", "**").replace(",", "")
    return str(eval(expr, {"__builtins__": {}}, MATH))


# ---------- Wikipedia ----------
@cached
def search_wiki(query: str) -> str:
    s = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "list": "search", "srsearch": query,
                "format": "json", "srlimit": 1},
        headers=HEADERS, timeout=10,
    ).json()
    hits = s["query"]["search"]
    if not hits:
        return "No results found."
    title = quote(hits[0]["title"].replace(" ", "_"))
    page = requests.get(
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{title}",
        headers=HEADERS, timeout=10,
    ).json()
    return f"{hits[0]['title']}: {page.get('extract', 'No summary.')[:1500]}"


# ---------- Open-Meteo ----------
WMO = {0: "clear", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
       45: "fog", 51: "drizzle", 61: "rain", 63: "rain", 65: "heavy rain",
       71: "snow", 73: "snow", 75: "heavy snow", 80: "showers",
       95: "thunderstorm"}


@cached
def get_weather(city: str) -> str:
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city.split(",")[0].strip(), "count": 1}, timeout=10,
    ).json()
    if not geo.get("results"):
        return "Unknown city."
    g = geo["results"][0]
    cur = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={"latitude": g["latitude"], "longitude": g["longitude"],
                "current": "temperature_2m,weather_code,wind_speed_10m"},
        timeout=10,
    ).json()["current"]
    return json.dumps({
        "city": g["name"],
        "temperature_c": cur["temperature_2m"],
        "condition": WMO.get(cur["weather_code"], "unknown"),
        "wind_kmh": cur["wind_speed_10m"],
    })


FUNCS = {"calculator": calculator, "search_wiki": search_wiki,
         "get_weather": get_weather}
PARAMS = {"calculator": "expression", "search_wiki": "query",
          "get_weather": "city"}

if __name__ == "__main__":  # quick test
    print(calculator("12*(3+4)"))
    print(search_wiki("Eiffel Tower")[:200])
    print(get_weather("Berlin"))