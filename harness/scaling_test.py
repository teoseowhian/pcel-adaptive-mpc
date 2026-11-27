"""Second response test, as in the companion field study (Teo et al., E&B Rev 14-17, Section 4.6).

Cooling power is scaled by (1 + eps), eps in {-20%, -10%, +10%, +20%}, over the WHOLE 12-step input window, in
physical units, with all other inputs held at their recorded values (variant 'Q'); a second variant also scales the
chilled-water temperature difference by the same factor, so Q = k * flow * dT still holds (variant 'Q+dT').
A window responds correctly when dPMV/eps < 0 (any change of the right sign counts).

Usage: python scaling_test.py keras <seed> <out.pkl>   (retrains LSTM, PCDL, V1-V5 with the seed, as run_keras_models.py)
       python scaling_test.py student <out.pkl>        (the ten saved Adaptive PCEL distilled networks)
"""
import os, sys, glob, pickle, io, contextlib, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
split = pickle.load(open(os.path.join(HERE, "..", "work", "common_split.pkl"), "rb"))
W = split["W"]; fmin, frng = split["feat_min"], split["feat_range"]
IQ, ID = 0, 2
EPS = [-0.2, -0.1, 0.1, 0.2]
DAYS = ["oct2", "oct8"]

def raw(Xs): return Xs * frng + fmin
def scaled(Xr): return (Xr - fmin) / frng
def perturbed(day, eps, with_dt):
    Xr = raw(np.asarray(W[day]["X"], np.float64)).copy()
    Xr[:, :, IQ] *= (1 + eps)
    if with_dt: Xr[:, :, ID] *= (1 + eps)
    return Xr

def rates(predict):
    """predict(raw_windows) -> PMV. Returns share of correct-sign windows per day/variant, averaged over eps."""
    out = {}
    for day in DAYS:
        Xr0 = raw(np.asarray(W[day]["X"], np.float64)); base = predict(Xr0)
        run = Xr0[:, -1, IQ] > 1000.0          # running-cooling windows (last-step cooling above 1 kW)
        for var, wdt in (("Q", False), ("Q+dT", True)):
            ok = np.array([(predict(perturbed(day, e, wdt)) - base) / e < 0 for e in EPS])   # (eps, windows)
            out[(day, var)] = float(ok.mean()); out[(day, var, "running")] = float(ok[:, run].mean())
            out[(day, var, "n_running")] = int(run.sum())
    return out

if sys.argv[1] == "keras":
    import tensorflow as tf
    sys.path.insert(0, os.path.join(HERE, ".."))
    import src.Pcdl as pcdl, src.lstm as lstm_mod, src.pcel as pcel_mod
    import logging; logging.getLogger("pcdl_simple").setLevel(logging.WARNING); logging.getLogger("main").setLevel(logging.WARNING)
    from scipy.optimize import minimize
    seed, out_path = int(sys.argv[2]), sys.argv[3]
    pmv_min, pmv_rng = float(split["pmv_min"][0]), float(split["pmv_range"][0])
    data = {"X_train": W["fit"]["X"], "y_train": W["fit"]["ys"], "X_val": W["tune"]["X"], "y_val": W["tune"]["ys"],
            "feat_scaler": None, "pmv_scaler": None}
    quiet = lambda fn, *a: (lambda b: (contextlib.redirect_stdout(b).__enter__(), fn(*a))[1])(io.StringIO())
    models = {}
    tf.keras.utils.set_random_seed(seed); models["LSTM"] = quiet(lstm_mod.train_lstm, data["X_train"], data["y_train"], data["X_val"], data["y_val"])[0]
    tf.keras.utils.set_random_seed(seed); models["PCDL"] = quiet(pcdl.train_model, data)[0]
    names = []
    for v in pcel_mod.VARIANTS:
        tf.keras.utils.set_random_seed(seed + hash(v["name"]) % 1000)
        models[v["name"]] = quiet(pcdl.train_variant, data, v)[0]; names.append(v["name"])
    sys.stdout = sys.__stdout__
    def f(m): return lambda Xr: m(tf.constant(scaled(Xr), tf.float32), training=False).numpy().ravel() * pmv_rng + pmv_min
    Pm = np.column_stack([f(models[n])(raw(W["tune"]["X"])) for n in names])
    w = minimize(lambda w: np.mean((Pm @ w - W["tune"]["y"]) ** 2), np.full(5, .2), method="SLSQP",
                 bounds=[(0, 1)] * 5, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}]).x
    ens_eq = lambda Xr: np.mean([f(models[n])(Xr) for n in names], axis=0)
    ens_opt = lambda Xr: np.column_stack([f(models[n])(Xr) for n in names]) @ w
    res = {"LSTM": rates(f(models["LSTM"])), "PCDL (single)": rates(f(models["PCDL"])),
           "PCEL (equal weights)": rates(ens_eq), "PCEL (optimised weights)": rates(ens_opt)}
    pickle.dump({"seed": seed, "rates": res}, open(out_path, "wb")); print("seed", seed, "done")
else:
    import onnxruntime as ort
    out_path = sys.argv[2]; res = []
    for pkg in sorted(glob.glob(os.path.join(HERE, "..", "work", "Models", "AdaptivePCEL_*"))):
        s = ort.InferenceSession(os.path.join(pkg, "pmv_forecast_student_raw_input.onnx"), providers=["CPUExecutionProvider"])
        name = s.get_inputs()[0].name
        res.append(rates(lambda Xr: s.run(None, {name: Xr.astype(np.float32)})[0].ravel()))
    pickle.dump({"rates": res}, open(out_path, "wb")); print(len(res), "students done")
