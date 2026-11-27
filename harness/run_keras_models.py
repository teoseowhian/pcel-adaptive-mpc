"""Train the ORIGINAL Keras LSTM (lstm.py), PCDL (Pcdl.py) and PCEL (pcel.py variants V1-V5)
on the same gap-aware split used by Step 11 (Adaptive PCEL), and score them on the same
2 Oct / 8 Oct test windows.

Usage: python run_keras_models.py <seed> <out.pkl>
"""
import os, sys, time, pickle, io, contextlib
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import tensorflow as tf

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(SRC))
import src.Pcdl as pcdl          # original PCDL library
import src.lstm as lstm_mod      # original LSTM
import src.pcel as pcel_mod      # original PCEL (variant configs V1-V5)
import logging
logging.getLogger("pcdl_simple").setLevel(logging.WARNING)
logging.getLogger("main").setLevel(logging.WARNING)

seed = int(sys.argv[1]); out_path = sys.argv[2]
split = pickle.load(open(os.path.join(os.path.dirname(__file__), "..", "work", "common_split.pkl"), "rb"))
W, PERT = split["W"], split["perturbed"]
pmv_min, pmv_rng = float(split["pmv_min"][0]), float(split["pmv_range"][0])
to_real = lambda ys: np.asarray(ys).ravel() * pmv_rng + pmv_min

data = {"X_train": W["fit"]["X"], "y_train": W["fit"]["ys"],
        "X_val": W["tune"]["X"], "y_val": W["tune"]["ys"], "feat_scaler": None, "pmv_scaler": None}

def quiet(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        return fn(*a, **k)

models, train_time = {}, {}
tf.keras.utils.set_random_seed(seed)
t0 = time.time(); m, _ = quiet(lstm_mod.train_lstm, data["X_train"], data["y_train"], data["X_val"], data["y_val"])
models["LSTM"], train_time["LSTM"] = m, time.time() - t0

tf.keras.utils.set_random_seed(seed)
t0 = time.time(); m = quiet(pcdl.train_model, data)[0]
models["PCDL (single, default λ)"], train_time["PCDL (single, default λ)"] = m, time.time() - t0

for v in pcel_mod.VARIANTS:
    tf.keras.utils.set_random_seed(seed + hash(v["name"]) % 1000)
    t0 = time.time(); m, _ = quiet(pcdl.train_variant, data, v)
    models[f"PCDL {v['name']}"], train_time[f"PCDL {v['name']}"] = m, time.time() - t0

def pred(model, X):
    return to_real(model(tf.constant(X, tf.float32), training=False).numpy())

pcdl_names = [f"PCDL {v['name']}" for v in pcel_mod.VARIANTS]
splits = ["tune", "oct2", "oct8"]
P = {name: {s: pred(m, W[s]["X"]) for s in splits} for name, m in models.items()}
R = {name: {s: {k: pred(m, PERT[s][k]) - P[name][s] for k in ["cooling", "offcoil", "rh"]} for s in splits}
     for name, m in models.items()}

# PCEL equal weights (pcel.py)
P["PCEL (equal weights, pcel.py)"] = {s: np.mean([P[n][s] for n in pcdl_names], axis=0) for s in splits}
R["PCEL (equal weights, pcel.py)"] = {s: {k: np.mean([R[n][s][k] for n in pcdl_names], axis=0) for k in ["cooling", "offcoil", "rh"]} for s in splits}
# PCEL optimised weights (SLSQP, fitted on the tune block, as in the ASIM paper)
from scipy.optimize import minimize
Pm = np.column_stack([P[n]["tune"] for n in pcdl_names]); yt = W["tune"]["y"]
res = minimize(lambda w: np.mean((Pm @ w - yt) ** 2), np.full(5, .2), method="SLSQP",
               bounds=[(0, 1)] * 5, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])
w_opt = res.x
P["PCEL (SLSQP weights)"] = {s: np.column_stack([P[n][s] for n in pcdl_names]) @ w_opt for s in splits}
R["PCEL (SLSQP weights)"] = {s: {k: np.column_stack([R[n][s][k] for n in pcdl_names]) @ w_opt for k in ["cooling", "offcoil", "rh"]} for s in splits}

# Speed: one forecast call (batch 1) and a finite-difference gradient call (batch 8)
def latency(fns, batch):
    x = tf.constant(W["oct2"]["X"][:batch], tf.float32)
    for f in fns: f(x, training=False)
    ts = []
    for _ in range(100):
        t = time.perf_counter()
        for f in fns: f(x, training=False)
        ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))
speed = {"LSTM": (latency([models["LSTM"]], 1), latency([models["LSTM"]], 8)),
         "PCDL (single, default λ)": (latency([models["PCDL (single, default λ)"]], 1), latency([models["PCDL (single, default λ)"]], 8)),
         "PCEL (5 learners)": (latency([models[n] for n in pcdl_names], 1), latency([models[n] for n in pcdl_names], 8))}
def latency_compiled(ms, batch):
    x = tf.constant(W["oct2"]["X"][:batch], tf.float32)
    fs = [tf.function(lambda z, mm=mm: mm(z, training=False), reduce_retracing=True) for mm in ms]
    for _ in range(3):
        for f in fs: f(x)
    ts = []
    for _ in range(200):
        t = time.perf_counter()
        for f in fs: f(x)
        ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))
speed_tf = {"LSTM": (latency_compiled([models["LSTM"]], 1), latency_compiled([models["LSTM"]], 8)),
            "PCDL (single, default λ)": (latency_compiled([models["PCDL (single, default λ)"]], 1), latency_compiled([models["PCDL (single, default λ)"]], 8)),
            "PCEL (5 learners)": (latency_compiled([models[n] for n in pcdl_names], 1), latency_compiled([models[n] for n in pcdl_names], 8))}
params = {n: int(m.count_params()) for n, m in models.items()}

pickle.dump({"seed": seed, "P": P, "R": R, "w_opt": dict(zip(pcdl_names, w_opt)), "train_time": train_time,
             "speed": speed, "speed_tf": speed_tf, "params": params}, open(out_path, "wb"))
print("seed", seed, "done", {k: round(v, 1) for k, v in train_time.items()})
