"""Combine Keras (LSTM / PCDL / PCEL) seeds, Step 11 Adaptive PCEL seeds and the saved ONNX package
into one comparison on the same test windows."""
import glob, pickle, os, re
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

HERE = os.path.join(os.path.dirname(__file__), "..", "work")
split = pickle.load(open(f"{HERE}/common_split.pkl", "rb"))
W = split["W"]
Y = {s: W[s]["y"] for s in ["oct2", "oct8"]}
YNOW = {s: W[s]["y_now"] for s in ["oct2", "oct8"]}
BETA = 0.1  # same online bias rate as Step 11 layer 1

def met(y, p):
    e = p - y; ss = ((y - y.mean()) ** 2).sum()
    return dict(RMSE=np.sqrt((e ** 2).mean()), MAE=np.abs(e).mean(), R2=1 - (e ** 2).sum() / ss, Bias=e.mean())

def online_bias(pred):
    """Prequential additive bias, streamed 2 Oct then 8 Oct (forecast, then learn from realised PMV)."""
    b, out = 0.0, {}
    for s in ["oct2", "oct8"]:
        o = []
        for p, y in zip(pred[s], Y[s]):
            o.append(p + b); b += BETA * (y - p - b)
        out[s] = np.array(o)
    return out

def phys(resp):
    dq = np.concatenate([resp[s]["cooling"] for s in ["oct2", "oct8"]])
    do = np.concatenate([resp[s]["offcoil"] for s in ["oct2", "oct8"]])
    dr = np.concatenate([resp[s]["rh"] for s in ["oct2", "oct8"]])
    return {"cool_viol_%": 100 * np.mean(dq > 1e-3), "cool_effect_%": 100 * np.mean(dq < -1e-3),
            "median_dPMV_per_2kW": np.median(dq), "offcoil_viol_%": 100 * np.mean(do < -1e-3),
            "rh_viol_%": 100 * np.mean(dr < -1e-3)}

rows = []
def add(model, seed, pred, family, resp=None, mode="static"):
    r = {"model": model, "seed": seed, "family": family, "mode": mode}
    for s, lab in [("oct2", "2Oct"), ("oct8", "8Oct")]:
        for k, v in met(Y[s], pred[s]).items(): r[f"{lab}_{k}"] = v
    r["Both_RMSE"] = met(np.concatenate([Y["oct2"], Y["oct8"]]), np.concatenate([pred["oct2"], pred["oct8"]]))["RMSE"]
    if resp is not None: r.update(phys(resp))
    rows.append(r)

# persistence baseline
add("Persistence (PMV now)", 0, YNOW, "Baseline")

# ---- Keras: original lstm.py / Pcdl.py / pcel.py ----
speed, params, wopt, ttime = [], [], [], []
for f in sorted(glob.glob(f"{HERE}/keras_seed*.pkl")):
    d = pickle.load(open(f, "rb")); sd = d["seed"]
    for name, P in d["P"].items():
        fam = "LSTM" if name == "LSTM" else ("PCEL" if name.startswith("PCEL") else "PCDL")
        add(name, sd, P, fam, d["R"][name])
        if name in ("LSTM", "PCDL (single, default λ)", "PCEL (equal weights, pcel.py)", "PCEL (SLSQP weights)"):
            add(name + " + online bias", sd, online_bias(P), fam, d["R"][name], mode="online")
    speed.append(d.get("speed_tf", None));  params.append(d["params"]); wopt.append(d["w_opt"]); ttime.append(d["train_time"])

# ---- Step 11 Adaptive PCEL (PyTorch), several seeds ----
pick = {"Adaptive PCEL: regime Hedge + bias, models only": "Adaptive: regime Hedge + bias, models only",
        "Adaptive PCEL: full (incl. persistence)": "Adaptive: regime Hedge + bias (L1+L2 full)",
        "Adaptive PCEL: student + online bias": "Student + online bias (L5+L1)",
        "Adaptive PCEL: full system L1-L5": "Full system: student + bias + drift retraining (L1-L5)",
        "Adaptive PCEL: student (static)": "Student (L3+L5, static)",
        "Step11 PCEL equal weights (learned-λ pool)": "PCEL equal weights (new PCDL pool)",
        "Step11 Bagging-LSTM": "Bagging-LSTM (Step 7, deployed)"}
for f in sorted(glob.glob(f"{HERE}/common_split*.pkl")):
    d = pickle.load(open(f, "rb"))
    m = re.search(r"seed(\d+)", f); sd = int(m.group(1)) if m else 42
    yd = d["stream_day"]
    for label, key in pick.items():
        p = d["forecasts"][key]
        add(label, sd, {"oct2": p[yd == "oct2"], "oct8": p[yd == "oct8"]}, "Adaptive PCEL" if "Adaptive" in label else "Step 11 reference",
            mode="online" if ("bias" in key or "Hedge" in key or "drift" in key) else "static")
    if d.get("resp_table") is not None:
        rt = d["resp_table"]
        for label, key in pick.items():
            if key in rt.index:
                rows_idx = [i for i, r in enumerate(rows) if r["model"] == label and r["seed"] == sd]
                for i in rows_idx:
                    rows[i]["cool_viol_%"] = 100 * rt.loc[key].iloc[0]
                    rows[i]["median_dPMV_per_2kW"] = rt.loc[key].iloc[1]
                    rows[i]["cool_effect_%"] = 100 * rt.loc[key].iloc[2]

# ---- saved ONNX package from Downloads ----
s = pickle.load(open(f"{HERE}/saved_student.pkl", "rb"))
add("Saved package: ONNX student (static)", 0, s["static"], "Adaptive PCEL (saved package)", s["resp"])
add("Saved package: ONNX student + online_runtime bias", 0, s["online"], "Adaptive PCEL (saved package)", s["resp"], mode="online")

df = pd.DataFrame(rows)
df.to_csv(f"{HERE}/all_runs.csv", index=False)
cols = ["2Oct_RMSE", "2Oct_R2", "2Oct_Bias", "8Oct_RMSE", "Both_RMSE", "cool_effect_%", "cool_viol_%", "median_dPMV_per_2kW", "offcoil_viol_%", "rh_viol_%"]
agg = df.groupby(["family", "model", "mode"])[cols].agg(["mean", "std"])
n = df.groupby(["family", "model", "mode"]).size().rename("n_seeds")
summary = pd.concat([n, agg], axis=1)
summary.columns = ["n_seeds"] + [f"{a}_{b}" for a, b in agg.columns]
summary = summary.sort_values("Both_RMSE_mean")
summary.to_csv(f"{HERE}/summary.csv")

# paired tests across Keras seeds
def paired(a, b, col="Both_RMSE"):
    A = df[df.model == a].set_index("seed")[col]; B = df[df.model == b].set_index("seed")[col]
    idx = A.index.intersection(B.index)
    p = wilcoxon(A[idx], B[idx]).pvalue if len(idx) >= 5 else np.nan
    return len(idx), A[idx].mean(), B[idx].mean(), (A[idx] < B[idx]).sum(), p
tests = {}
for a, b in [("PCEL (equal weights, pcel.py)", "LSTM"), ("PCEL (SLSQP weights)", "LSTM"),
             ("PCEL (equal weights, pcel.py)", "PCDL (single, default λ)"), ("PCDL (single, default λ)", "LSTM"),
             ("PCEL (equal weights, pcel.py) + online bias", "PCEL (equal weights, pcel.py)"),
             ("LSTM + online bias", "LSTM")]:
    tests[f"{a}  vs  {b}"] = paired(a, b)
tests = pd.DataFrame(tests, index=["n", "mean_A", "mean_B", "A better in n seeds", "Wilcoxon p"]).T

speed = [x for x in speed if x]
sp = pd.DataFrame([{k: v[0] for k, v in x.items()} for x in speed]).median().rename("batch1_ms").to_frame()
sp["batch8_ms"] = pd.DataFrame([{k: v[1] for k, v in x.items()} for x in speed]).median()
sp.loc["Adaptive PCEL ONNX student"] = s["speed"]
pr = pd.DataFrame(params).iloc[0]
pickle.dump({"summary": summary, "tests": tests, "speed": sp, "params": pr,
             "w_opt": pd.DataFrame(wopt).mean(), "train_time": pd.DataFrame(ttime).mean()}, open(f"{HERE}/compare.pkl", "wb"))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 55)
print(summary[["n_seeds", "2Oct_RMSE_mean", "2Oct_RMSE_std", "2Oct_R2_mean", "8Oct_RMSE_mean", "Both_RMSE_mean", "Both_RMSE_std",
               "cool_effect_%_mean", "cool_viol_%_mean", "median_dPMV_per_2kW_mean"]].round(4).to_string())
print(); print(tests.round(4).to_string()); print(); print(sp.round(3)); print(); print(pr); print(pd.DataFrame(wopt).mean().round(3))
