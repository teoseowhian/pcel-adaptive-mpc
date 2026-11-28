"""Compare the Adaptive PCEL runs in which only SEED changed (bagging, PCDL-retraining and student seeds fixed)
with runs in which those member seeds were also offset by SEED (reply to review A5, 28 Nov 2026).

The second set was produced by the Step 11 notebook with three lines changed:
    np.random.default_rng(1000 + i)  -> np.random.default_rng(1000 + 100 * SEED + i)   (bagging resamples)
    seed=1000 + i / seed=2000 + i      -> seed=1000 + 100 * SEED + i / seed=2000 + 100 * SEED + i
    distil_student(..., seed=3000)    -> distil_student(..., seed=3000 + SEED)
run for SEED in 42, 7, 123, 2026, 99, 11, 21, 31, 41, 51, with each run's common_split.pkl saved as
work_var/common_split_var_seed<SEED>.pkl."""
import glob, pickle, numpy as np, os, sys
from scipy.stats import mannwhitneyu
HERE = os.path.dirname(os.path.abspath(__file__))
def online_bias(p, y, beta=0.1):
    b, out = 0.0, []
    for pi, yi in zip(p, y):
        out.append(pi + b); b += beta * (yi - pi - b)
    return np.array(out)
def rmse(p, y): return float(np.sqrt(np.mean((np.asarray(p) - y) ** 2)))
def runs(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        d = pickle.load(open(f, "rb")); y = np.asarray(d["stream_y"]); fc = d["forecasts"]
        r = {"Adaptive PCEL": rmse(fc["Adaptive: regime Hedge + bias, models only"], y),
             "Student + live bias": rmse(fc["Student + online bias (L5+L1)"], y),
             "Learned-λ pool + online bias": rmse(online_bias(fc["PCEL equal weights (new PCDL pool)"], y), y),
             "Bagging-LSTM (static)": rmse(fc["Bagging-LSTM (Step 7, deployed)"], y)}
        rt = d.get("resp_table")
        col = [c for c in rt.columns if "cooling effect" in str(c)][0]
        r["Student response (share)"] = float(rt.loc["Student (L3+L5, static)", col])
        r["Learned-λ pool response (share)"] = float(rt.loc["PCEL equal weights (new PCDL pool)", col])
        for k, v in r.items(): out.setdefault(k, []).append(v)
    return {k: np.array(v) for k, v in out.items()}
a = runs(f"{HERE}/../work/common_split*.pkl")
b = runs(f"{HERE}/../work_var/common_split_var_seed*.pkl")
print(f"runs: SEED only = {len(a['Adaptive PCEL'])}, all seeds varied = {len(b['Adaptive PCEL'])}")
for k in a:
    if k in b:
        p = mannwhitneyu(a[k], b[k]).pvalue if len(b[k]) > 2 else float("nan")
        print(f"{k:32s} SEED only {a[k].mean():.4f} ± {a[k].std(ddof=1):.4f}   all varied {b[k].mean():.4f} ± {b[k].std(ddof=1) if len(b[k])>1 else 0:.4f}   MW p={p:.3f}")
