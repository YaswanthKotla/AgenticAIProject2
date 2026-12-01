import pandas as pd

d = pd.read_csv("results.csv")
m = d[(d.variant == "misleading") & d.atype.str.startswith("w_")]
m = m[m.first_tool == "search_wiki"]
m["recovered"] = m.tools_called.str.contains("get_weather")
m["has_temp"] = m.answer.str.contains(r"-?\d+(\.\d+)?\s*°?C", na=False)

print("Recovered:", m.recovered.mean())
print("Hallucinated temp (no recovery):",
      m[~m.recovered].has_temp.mean())