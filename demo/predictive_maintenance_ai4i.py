"""Predictive maintenance on the AI4I 2020 dataset (practice project).

Practice project on a public dataset. Not part of the university work.
AI4I 2020 is SYNTHETIC data that imitates a milling machine; it is not real plant data.

Question: with the same alert budget (inspect 5 % of operating points), how many
machine failures does a sensor-based ML model flag, compared with a simple
"time-based" rule that only looks at tool wear (like fixed-interval maintenance)?

Data: AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository,
CC BY 4.0, https://doi.org/10.24432/C5HS5C (introduced by Matzka, 2020).
Put ai4i2020.csv into data/raw/ before running.

Run:  python demo/predictive_maintenance_ai4i.py
Needs: Python 3.10+, numpy, pandas, scikit-learn, matplotlib.
"""
from pathlib import Path
import json
import logging

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "demo" / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

RED, PLUM, GREY, LINE = "#BE2B31", "#6E5E96", "#6B7079", "#868B94"
plt.rcParams["font.family"] = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
SEED, BUDGET = 42, 0.05

# 1. Load (the failure-mode columns are kept only for explaining results, never as inputs)
d = pd.read_csv(RAW / "ai4i2020.csv", encoding="utf-8-sig")
d["power_W"] = d["Torque [Nm]"] * d["Rotational speed [rpm]"] * 2 * np.pi / 60
d["temp_diff_K"] = d["Process temperature [K]"] - d["Air temperature [K]"]
d["type_code"] = d["Type"].map({"L": 0, "M": 1, "H": 2})
features = ["type_code", "Air temperature [K]", "Process temperature [K]",
            "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
            "power_W", "temp_diff_K"]
modes = ["TWF", "HDF", "PWF", "OSF", "RNF"]
mode_names = {"TWF": "Tool wear", "HDF": "Heat dissipation", "PWF": "Power",
              "OSF": "Overstrain", "RNF": "Random"}
y = d["Machine failure"]
# one main mode per failure (first listed mode; a few rows carry two modes, a few none)
def main_mode(r):
    for m in modes:
        if r[m] == 1:
            return m
    return "none"
d["main_mode"] = np.where(y == 1, d.apply(main_mode, axis=1), "")
modes_plot = modes + ["none"]
mode_names["none"] = "No mode given"

# 2. Split: 75 % train, 25 % test, same failure share in both
tr, te = train_test_split(d.index, test_size=0.25, stratify=y, random_state=SEED)

model = RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                               class_weight="balanced_subsample",
                               random_state=SEED, n_jobs=-1)
model.fit(d.loc[tr, features], y.loc[tr])
risk_ml = model.predict_proba(d.loc[te, features])[:, 1]
risk_rule = d.loc[te, "Tool wear [min]"].to_numpy(dtype=float)   # "time-based" proxy

def flagged(scores):
    k = int(round(BUDGET * len(scores)))
    return d.loc[te].iloc[np.argsort(-scores, kind="stable")[:k]]

res = {}
for name, s in [("Tool-wear rule (time-based proxy)", risk_rule), ("ML model (random forest)", risk_ml)]:
    f = flagged(s)
    res[name] = {
        "alerts": int(len(f)),
        "failures_caught": int(f["Machine failure"].sum()),
        "recall": round(f["Machine failure"].sum() / y.loc[te].sum(), 3),
        "precision": round(f["Machine failure"].mean(), 3),
        "caught_by_main_mode": {m: int((f["main_mode"] == m).sum()) for m in modes_plot},
    }
res["ML model (random forest)"]["roc_auc"] = round(roc_auc_score(y.loc[te], risk_ml), 3)
res["ML model (random forest)"]["average_precision"] = round(average_precision_score(y.loc[te], risk_ml), 3)

summary = {
    "data": {"rows": int(len(d)), "failures": int(y.sum()),
             "failures_by_mode_all": {m: int(d[m].sum()) for m in modes},
             "test_rows": int(len(te)), "test_failures": int(y.loc[te].sum()),
             "test_failures_by_main_mode": {m: int((d.loc[te, "main_mode"] == m).sum()) for m in modes_plot},
             "synthetic": True},
    "alert_budget_share": BUDGET,
    "results": res,
}
(OUT / "metrics.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

# 3. Figure: failures caught with the same alert budget, split by failure mode
cols = {"TWF": GREY, "HDF": RED, "PWF": PLUM, "OSF": "#8F2226", "RNF": "#B9BCC2", "none": "#D5D7DB"}
fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
names = list(res.keys())
for i, n in enumerate(names):
    left = 0
    for m in modes_plot:
        v = res[n]["caught_by_main_mode"][m]
        if v:
            ax.barh(i, v, left=left, color=cols[m], edgecolor="white", height=0.55,
                    label=mode_names[m] if i == 1 or (i == 0 and m == "TWF") else None)
            if v >= 3:
                ax.text(left + v / 2, i, str(v), va="center", ha="center", color="white", fontsize=9, fontweight="bold")
            left += v
    ax.text(left + 1, i, f"{res[n]['failures_caught']} of {summary['data']['test_failures']}",
            va="center", fontsize=9.5, color="#222222")
ax.set_yticks(range(len(names)), [n.replace(" (", "\n(") for n in names], fontsize=9)
ax.set_xlim(0, summary["data"]["test_failures"])
ax.set_xlabel(f"Failures flagged when {int(BUDGET*100)} % of test points get an alert")
ax.set_title("AI4I 2020 (synthetic) test set: same alert budget, two strategies", fontsize=10.5, loc="left")
h, l = ax.get_legend_handles_labels()
uniq = dict(zip(l, h))
ax.legend(uniq.values(), uniq.keys(), frameon=False, fontsize=8.5, ncol=6,
          loc="upper center", bbox_to_anchor=(0.45, -0.32))
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / "alerts-by-failure-mode.png", facecolor="white")
print("saved", OUT / "alerts-by-failure-mode.png")
