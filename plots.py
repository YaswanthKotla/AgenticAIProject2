import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("results.csv")
ORDER = ["no_tools", "minimal", "standard", "verbose", "misleading"]
TOOL_V = ORDER[1:]


def b(s):
    return s.map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})


for c in ["selection_correct", "answer_correct", "missed_call",
          "unnecessary_call", "hit_max_steps"]:
    if c in df:
        df[c] = b(df[c])
tool = df[df.variant != "no_tools"]

# Fig 1: selection heatmap (H1)
pv = tool.pivot_table(index="variant", columns="atype",
                      values="selection_correct", aggfunc="mean")
pv = pv.reindex(TOOL_V)
fig, ax = plt.subplots(figsize=(7, 3.5))
im = ax.imshow(pv.values, cmap="RdYlGn", vmin=0, vmax=1)
ax.set_xticks(range(len(pv.columns)), pv.columns)
ax.set_yticks(range(len(pv.index)), pv.index)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        ax.text(j, i, f"{pv.values[i, j]:.0%}", ha="center", va="center")
fig.colorbar(im, label="Selection accuracy")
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
fm = [c for c in ["missed_call", "unnecessary_call", "hit_max_steps"]
      if c in tool]
tool.groupby("variant")[fm].mean().reindex(TOOL_V).plot(
    kind="bar", figsize=(7, 3.5))
plt.ylabel("Rate")
plt.title("Failure modes by variant")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("fig5_failures.png", dpi=200)

print("Saved fig1–fig5")