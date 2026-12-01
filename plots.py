import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("results.csv")
ORDER = ["no_tools", "minimal", "standard", "verbose", "misleading"]
TOOL_V = ORDER[1:]


def to_rate(series):
    return (
        series.astype("string")
            .str.lower()
            .map({"true": 1.0, "false": 0.0})
    )


for c in [
    "selection_correct",
    "answer_correct",
    "missed_call",
    "unnecessary_call",
    "hit_max_steps",
]:
    if c in df.columns:
        df[c] = to_rate(df[c])

tool = df[df["variant"] != "no_tools"].copy()

# Fig 1: selection heatmap (H1)

column_order = ["none", "num", "text", "w_temp", "w_diff", "w_mul"]
column_labels = [
    "No Tools",
    "Calculator",
    "Wikipedia",
    "Weather",
    "Weather &\nDifference",
    "Weather &\nMultiplication",
]
pv = tool.pivot_table(index="variant", columns="atype",
                      values="selection_correct", aggfunc="mean")
pv = pv.reindex(index=TOOL_V, columns=column_order)
fig, ax = plt.subplots(figsize=(10, 6))
im = ax.imshow(pv.values, cmap="RdYlGn", vmin=0, vmax=1)

ax.set_xticks(range(len(column_labels)))
ax.set_xticklabels(column_labels)
ax.set_yticks(range(len(pv.index)))
ax.set_yticklabels(pv.index)

for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        ax.text(j, i, f"{pv.values[i, j]:.2f}", ha="center", va="center")
fig.colorbar(im, label="Tool-Selection accuracy", shrink=0.8)
ax.set_title("Tool selection accuracy by description variant")
fig.tight_layout()
fig.savefig("fig1_selection_heatmap.png", dpi=200)

# Fig 2: cost vs accuracy (H2)
g = tool.groupby("variant").agg(tok=("prompt_tokens", "mean"),
                                acc=("selection_correct", "mean"))
g = g.reindex(TOOL_V)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(g.index, g.tok, color="steelblue")
ax.set_ylabel("Mean prompt tokens")
ax2 = ax.twinx()
ax2.plot(g.index, g.acc, "o-", color="darkorange")
ax2.set_ylim(0, 1)
ax2.set_ylabel("Selection accuracy", color="darkorange")
ax.set_title("Context cost vs. accuracy")
fig.tight_layout()
fig.savefig("fig2_cost_vs_accuracy.png", dpi=200)

# Fig 3: name vs description adherence (H3)
mis = tool[tool.adherence.notna() & (tool.adherence != "")]
ct = pd.crosstab(mis.model, mis.adherence, normalize="index")
cols = [c for c in ["name", "description", "no_call", "other"] if c in ct]
ct[cols].plot(kind="barh", stacked=True, figsize=(6, 2.5),
              color=["#4c72b0", "#dd8452", "#999999", "#c44e52"][:len(cols)])
plt.xlabel("Share of choices (misleading variant)")
plt.title("Does the model follow the tool name or its description?")
plt.legend(bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.savefig("fig3_adherence.png", dpi=200)

# Fig 4: answer accuracy incl. baseline
aa = df[df.answer_correct.notna()].pivot_table(
    index="atype", columns="variant", values="answer_correct", aggfunc="mean")
aa = aa[[v for v in ORDER if v in aa]]
aa.plot(kind="bar", figsize=(8, 3.5), ylim=(0, 1))
plt.ylabel("Answer accuracy")
plt.title("Final answer accuracy vs. no-tools baseline")
plt.xticks(rotation=0)
plt.legend(bbox_to_anchor=(1, 1))
plt.tight_layout()
plt.savefig("fig4_answer_accuracy.png", dpi=200)

# Fig 5: failure modes
# Fig 5: failure modes, using only applicable trials
variants = ["minimal", "standard", "verbose", "misleading"]

# Missed calls apply only when a tool is needed.
missed = (
    tool[tool["atype"] != "none"]
        .groupby("variant")["missed_call"]
        .mean()
)

# Unnecessary calls apply only when no tool is needed.
unnecessary = (
    tool[tool["atype"] == "none"]
        .groupby("variant")["unnecessary_call"]
        .mean()
)

failure_data = {
    "Missed call\n(tool needed)": missed,
    "Unnecessary call\n(no tool needed)": unnecessary,
}

# Include this metric only if your CSV has the column.
if "hit_max_steps" in tool.columns:
    failure_data["Hit max steps"] = (
        tool.groupby("variant")["hit_max_steps"].mean()
    )

failure = pd.DataFrame(failure_data).reindex(variants)

ax = failure.plot(kind="bar", figsize=(8, 4))
ax.set_ylabel("Rate within applicable trials")
ax.set_title("Failure modes by description condition")
ax.set_xticklabels(variants, rotation=0)
ax.set_ylim(0.0, 0.3)
ax.legend(title="Metric")
plt.tight_layout()
plt.savefig("fig5_failures.png", dpi=200)

print("Saved fig1–fig5")
