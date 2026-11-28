"""Circular block bootstrap of the pooled test RMSE (2 test days, 210 windows).

Blocks of L consecutive windows are resampled within each day, so autocorrelation within an hour is kept.
For each resample the RMSE of every seed is computed on the same resampled windows and averaged over seeds,
so the interval covers both test-window sampling and training-seed variation. Paired differences use the
same resample for both models.
The ablation "Learned-λ pool + online bias" separates the learned penalties from the regime weighting (Table 4).
"""
import glob, pickle, os, re, json
import numpy as np, pandas as pd

HERE = os.path.join(os.path.dirname(__file__), "..", "work")
split = pickle.load(open(f"{HERE}/common_split.pkl", "rb"))
W = split["W"]; DAYS = ["oct2", "oct8"]
Y = {s: np.asarray(W[s]["y"], float) for s in DAYS}
YNOW = {s: np.asarray(W[s]["y_now"], float) for s in DAYS}
BETA, L, B = 0.1, 12, 5000
rng = np.random.default_rng(2026)

def online_bias(pred):
    b, out = 0.0, {}
    for s in DAYS:
        o = []
        for p, y in zip(pred[s], Y[s]): o.append(p + b); b += BETA * (y - p - b)
        out[s] = np.array(o)
    return out

preds = {}   # model -> list of per-seed dicts {day: array}
def put(m, p): preds.setdefault(m, []).append({s: np.asarray(p[s], float) for s in DAYS})
put("Persistence", YNOW)
for f in sorted(glob.glob(f"{HERE}/keras_seed*.pkl")):
    d = pickle.load(open(f, "rb"))
    put("LSTM", d["P"]["LSTM"]); put("PCDL", d["P"]["PCDL (single, default λ)"])
    put("PCEL", d["P"]["PCEL (equal weights, pcel.py)"]); put("PCEL (optimised weights)", d["P"]["PCEL (SLSQP weights)"])
    put("PCDL V3", d["P"]["PCDL V3_Combined"])
    put("LSTM + online bias", online_bias(d["P"]["LSTM"]))
    put("PCEL + online bias", online_bias(d["P"]["PCEL (equal weights, pcel.py)"]))
pick = {"Adaptive PCEL": "Adaptive: regime Hedge + bias, models only",
        "Distilled network + online bias": "Student + online bias (L5+L1)",
        "Distilled network (static)": "Student (L3+L5, static)",
        "PCEL pool, learned λ (static)": "PCEL equal weights (new PCDL pool)",
        "Adaptive incl. persistence": "Adaptive: regime Hedge + bias (L1+L2 full)"}
for f in sorted(glob.glob(f"{HERE}/common_split*.pkl")):
    d = pickle.load(open(f, "rb")); yd = d["stream_day"]
    for lab, key in pick.items():
        p = np.asarray(d["forecasts"][key]); put(lab, {s: p[yd == s] for s in DAYS})
    # ablation: learned-lambda pool with the same online bias but equal weights (no regime weighting)
    p = np.asarray(d["forecasts"]["PCEL equal weights (new PCDL pool)"])
    put("Learned-λ pool + online bias", online_bias({s: p[yd == s] for s in DAYS}))

n = {s: len(Y[s]) for s in DAYS}
def resample():
    idx = {}
    for s in DAYS:
        starts = rng.integers(0, n[s], size=int(np.ceil(n[s] / L)))
        idx[s] = (np.concatenate([np.arange(a, a + L) for a in starts]) % n[s])[: n[s]]
    return idx
def rmse_seedmean(m, idx):
    y = np.concatenate([Y[s][idx[s]] for s in DAYS])
    return np.mean([np.sqrt(np.mean((np.concatenate([p[s][idx[s]] for s in DAYS]) - y) ** 2)) for p in preds[m]])

full = {s: np.arange(n[s]) for s in DAYS}
models = list(preds)
pairs = [("PCEL (optimised weights)", "LSTM"), ("PCEL", "PCDL"), ("PCDL", "LSTM"), ("PCEL", "LSTM"), ("PCEL + online bias", "PCEL"), ("Adaptive PCEL", "PCEL + online bias"),
         ("Adaptive PCEL", "LSTM"), ("Distilled network + online bias", "PCEL + online bias"),
         ("Distilled network + online bias", "Adaptive PCEL"), ("Persistence", "Adaptive PCEL"),
         ("PCDL V3", "PCEL"), ("Learned-λ pool + online bias", "PCEL + online bias"),
         ("Adaptive PCEL", "Learned-λ pool + online bias"), ("Adaptive PCEL", "LSTM + online bias")]
boot = {m: [] for m in models}; dboot = {p: [] for p in pairs}
for _ in range(B):
    idx = resample(); r = {m: rmse_seedmean(m, idx) for m in models}
    for m in models: boot[m].append(r[m])
    for a, b in pairs: dboot[(a, b)].append(r[a] - r[b])

out = {"block_length_windows": L, "resamples": B, "rmse": {}, "differences": {}}
for m in models:
    v = np.array(boot[m]); out["rmse"][m] = {"seeds": len(preds[m]), "rmse": rmse_seedmean(m, full),
                                             "ci_lo": float(np.percentile(v, 2.5)), "ci_hi": float(np.percentile(v, 97.5))}
for a, b in pairs:
    v = np.array(dboot[(a, b)]); est = rmse_seedmean(a, full) - rmse_seedmean(b, full)
    out["differences"][f"{a} - {b}"] = {"diff": est, "ci_lo": float(np.percentile(v, 2.5)), "ci_hi": float(np.percentile(v, 97.5)),
                                         "rel_%": 100 * est / rmse_seedmean(b, full),
                                         "p_two_sided": float(min(1, 2 * min(np.mean(v <= 0), np.mean(v >= 0))))}
print(pd.DataFrame(out["rmse"]).T.round(4).to_string()); print()
print(pd.DataFrame(out["differences"]).T.round(4).to_string())
json.dump(out, open(f"{HERE}/bootstrap_ci.json", "w"), indent=1)
