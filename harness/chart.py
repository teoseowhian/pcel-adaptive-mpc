import pickle, os
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.join(os.path.dirname(__file__), "..", "work")
df = pd.read_csv(f"{HERE}/all_runs.csv")
order = [("LSTM", "LSTM"), ("PCDL (single, default λ)", "PCDL"), ("PCEL (equal weights, pcel.py)", "PCEL"),
         ("PCEL (SLSQP weights)", "PCEL (opt. weights)"),
         ("PCEL (equal weights, pcel.py) + online bias", "PCEL + live offset"),
         ("Adaptive PCEL: regime Hedge + bias, models only", "Adaptive PCEL"),
]
grey, blue, green, light = "#9aa0a6", "#3b6ea8", "#2e8b57", "#c9ced4"
colors = [grey, grey, blue, blue, blue, green]
m = [df[df.model == k]["Both_RMSE"] for k, _ in order]
q = [df[df.model == k]["cool_effect_%"] for k, _ in order]

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
x = np.arange(len(order))
ax[0].bar(x, [v.mean() for v in m], yerr=[v.std() if len(v) > 1 else 0 for v in m], color=colors, capsize=3)
for i, v in enumerate(m):
    ax[0].text(i, v.mean() + (v.std() if len(v) > 1 else 0) + 0.004, f"{v.mean():.3f}", ha="center", fontsize=8)
ax[0].set_xticks(x, [l for _, l in order], rotation=40, ha="right", fontsize=8)
ax[0].set_ylabel("PMV forecast RMSE, 2 Oct + 8 Oct (lower is better)")
ax[0].set_title("Accuracy on unseen days", loc="left", fontsize=11)
ax[0].spines[["top", "right"]].set_visible(False)

x2 = np.arange(len(order))
ax[1].bar(x2, [v.mean() for v in q], yerr=[v.std() if len(v) > 1 else 0 for v in q], color=colors, capsize=3)
for i, v in enumerate(q):
    ax[1].text(i, min(v.mean() + (v.std() if len(v) > 1 else 0) + 2, 103), f"{v.mean():.0f}%", ha="center", fontsize=8)
ax[1].set_xticks(x2, [l for _, l in order], rotation=40, ha="right", fontsize=8)
ax[1].set_ylabel("% of test windows where +2 kW cooling lowers forecast PMV")
ax[1].set_ylim(0, 110)
ax[1].set_title("Physical response to cooling (higher is better)", loc="left", fontsize=11)
ax[1].spines[["top", "right"]].set_visible(False)
n = df[df.model == "LSTM"].shape[0]
fig.suptitle(f"PCEL vs PCDL vs LSTM vs Adaptive PCEL — same gap-aware split; bars = mean, whiskers = SD over seeds (Keras n={n})",
             fontsize=10, x=0.01, ha="left")
plt.tight_layout()
plt.savefig(f"{HERE}/pcel_model_comparison.png", dpi=160)
print("saved")
