import pandas as pd

df = pd.read_csv("results.csv")
tool = df[df.variant != "no_tools"]

print("H1 – Selection accuracy (variant × model):")
print(tool.pivot_table(index="variant", columns="model",
                       values="selection_correct", aggfunc="mean"))

print("\nSelection accuracy by task type:")
print(tool.pivot_table(index="variant", columns="atype",
                       values="selection_correct", aggfunc="mean"))

print("\nAnswer accuracy incl. no-tools baseline:")
print(df.pivot_table(index="variant", columns="atype",
                     values="answer_correct", aggfunc="mean"))

print("\nMissed / unnecessary calls:")
print(tool.groupby("variant")[["missed_call", "unnecessary_call"]].mean())

print("\nH2 – Cost:")
print(df.groupby("variant")[["prompt_tokens", "latency_s"]].mean())

print("\nH3 – Name vs description (misleading):")
mis = tool[tool.adherence.notna() & (tool.adherence != "")]
print(pd.crosstab(mis.model, mis.adherence, normalize="index"))

print("\nConsistency across reps:")
cons = tool.groupby(["model", "variant", "task_id"]).first_tool.agg(
    lambda s: s.fillna("").value_counts().iloc[0] / len(s))
print(cons.groupby(["model", "variant"]).mean())