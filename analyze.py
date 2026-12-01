import pandas as pd

df = pd.read_csv("results.csv")
tool = df[df["variant"] != "no_tools"].copy()

def as_rate_value(series):
    """Convert CSV True/False values to 1/0, preserving missing values."""
    return (
        series.astype("string")
        .str.lower()
        .map({"true": 1.0, "false": 0.0})
    )


for column in [
    "selection_correct",
    "answer_correct",
    "missed_call",
    "unnecessary_call",
]:
    if column in tool.columns:
        tool[column] = as_rate_value(tool[column])

print("H1 – Selection accuracy (variant × model):")
print(
    tool.pivot_table(
        index="variant",
        columns="model",
        values="selection_correct",
        aggfunc="mean",
    )
)

print("\nSelection accuracy by task type:")
print(
    tool.pivot_table(
        index="variant",
        columns="atype",
        values="selection_correct",
        aggfunc="mean",
    )
)

print("\nAnswer accuracy including the no-tools baseline:")
answer_df = df.copy()
answer_df["answer_correct"] = as_rate_value(answer_df["answer_correct"])
print(
    answer_df.pivot_table(
        index="variant",
        columns="atype",
        values="answer_correct",
        aggfunc="mean",
    )
)

# Missed calls: only tasks where a tool is expected.
needs_tool = tool[tool["atype"] != "none"]
missed = (
    needs_tool.groupby("variant")["missed_call"]
    .agg(events="sum", trials="count", rate="mean")
)
missed["rate_pct"] = missed["rate"] * 100

print("\nMissed calls – tool-required tasks only:")
print(missed[["events", "trials", "rate_pct"]].round(2))

# Unnecessary calls: only tasks where no tool is expected.
no_tool_needed = tool[tool["atype"] == "none"]
unnecessary = (
    no_tool_needed.groupby("variant")["unnecessary_call"]
    .agg(events="sum", trials="count", rate="mean")
)
unnecessary["rate_pct"] = unnecessary["rate"] * 100

print("\nUnnecessary calls – no-tool tasks only:")
print(unnecessary[["events", "trials", "rate_pct"]].round(2))

print("\nH2 – Cost:")
print(
    df.groupby("variant")[["prompt_tokens", "latency_s"]]
    .mean()
    .round(2)
)

print("\nH3 – Name vs. description (misleading condition):")
mis = tool[
    (tool["variant"] == "misleading")
    & tool["adherence"].notna()
    & (tool["adherence"] != "")
]
print(pd.crosstab(mis["model"], mis["adherence"], normalize="index").round(3))

print("\nConsistency across repetitions:")
cons = (
    tool.groupby(["model", "variant", "task_id"])["first_tool"]
    .agg(
        lambda s: s.fillna("").value_counts().iloc[0] / len(s)
    )
)
print(cons.groupby(["model", "variant"]).mean().round(3))