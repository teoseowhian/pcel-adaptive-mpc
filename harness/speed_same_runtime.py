"""Fair speed test: every forecaster timed in the SAME runtime.

(a) TensorFlow compiled graph (tf.function) — Keras rebuilds of LSTM, PCDL, PCEL (5 PCDL) and the
    distilled student (LSTM(32)-Dense(16)-Dense(1) with the input scaling folded in).
(b) ONNX Runtime — the same four architectures exported from PyTorch equivalents.
Weights do not affect latency, so architectures are timed with fresh weights.
Median of 300 calls, batch 1 (one forecast) and batch 8 (one finite-difference gradient call), 2 CPU threads.
"""
import os, time, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, tensorflow as tf, torch, onnxruntime as ort
from tensorflow.keras import layers, Model, Input

tf.config.threading.set_intra_op_parallelism_threads(2); tf.config.threading.set_inter_op_parallelism_threads(1)
torch.set_num_threads(2)
rng = np.random.default_rng(0)
X = {b: rng.random((b, 12, 7)).astype(np.float32) for b in (1, 8)}
N = 300

# ---------- Keras architectures (as in src/lstm.py, src/Pcdl.py and the Step 11 student) ----------
def k_lstm():
    i = Input((12, 7)); x = layers.LSTM(128, return_sequences=True)(i); x = layers.BatchNormalization()(x)
    x = layers.LSTM(64, return_sequences=True)(x); x = layers.BatchNormalization()(x)
    x = layers.LSTM(32)(x); x = layers.Dense(32, activation="relu")(x); x = layers.Dense(16, activation="relu")(x)
    return Model(i, layers.Dense(1)(x))
def k_pcdl():
    i = Input((12, 7)); x = layers.LSTM(64, return_sequences=True)(i); x = layers.LSTM(32)(x)
    x = layers.Dense(16, activation="relu")(x); return Model(i, layers.Dense(1)(x))
def k_student():
    i = Input((12, 7)); x = layers.Rescaling(1.0)(i); x = layers.LSTM(32)(x)
    x = layers.Dense(16, activation="relu")(x); x = layers.Dense(1)(x); return Model(i, layers.Rescaling(1.0)(x))

def time_calls(fn, x):
    for _ in range(10): fn(x)
    ts = []
    for _ in range(N):
        t = time.perf_counter(); fn(x); ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))

def tf_latency(models, b):
    fs = [tf.function(lambda z, m=m: m(z, training=False), reduce_retracing=True) for m in models]
    x = tf.constant(X[b])
    return time_calls(lambda z: [f(z) for f in fs], x)

tfm = {"LSTM": [k_lstm()], "PCDL (single)": [k_pcdl()], "PCEL (5 PCDL learners)": [k_pcdl() for _ in range(5)],
       "Adaptive PCEL distilled network": [k_student()]}
params = {k: int(sum(m.count_params() for m in v)) for k, v in tfm.items()}

# ---------- PyTorch equivalents -> ONNX -> ONNX Runtime ----------
class T(torch.nn.Module):
    def __init__(self, sizes, dense):
        super().__init__()
        self.rnn = torch.nn.ModuleList(); d = 7
        for h in sizes: self.rnn.append(torch.nn.LSTM(d, h, batch_first=True)); d = h
        fc = []
        for h in dense: fc += [torch.nn.Linear(d, h), torch.nn.ReLU()]; d = h
        fc.append(torch.nn.Linear(d, 1)); self.fc = torch.nn.Sequential(*fc)
    def forward(self, x):
        for r in self.rnn: x, _ = r(x)
        return self.fc(x[:, -1])
class Ens(torch.nn.Module):
    def __init__(self, ms): super().__init__(); self.ms = torch.nn.ModuleList(ms)
    def forward(self, x): return torch.stack([m(x) for m in self.ms]).mean(0)

tm = {"LSTM": T([128, 64, 32], [32, 16]), "PCDL (single)": T([64, 32], [16]),
      "PCEL (5 PCDL learners)": Ens([T([64, 32], [16]) for _ in range(5)]),
      "Adaptive PCEL distilled network": T([32], [16])}
so = ort.SessionOptions(); so.intra_op_num_threads = 2; so.inter_op_num_threads = 1
os.makedirs("/tmp/onnx_speed", exist_ok=True)
sess = {}
for k, m in tm.items():
    p = f"/tmp/onnx_speed/{k.split()[0]}_{len(k)}.onnx"; m.eval()
    torch.onnx.export(m, torch.zeros(1, 12, 7), p, input_names=["x"], output_names=["y"],
                      dynamic_axes={"x": {0: "b"}}, opset_version=17, dynamo=False)
    sess[k] = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"])

res = {}
for k in tfm:
    res[k] = {"params": params[k],
              "tf_b1_ms": tf_latency(tfm[k], 1), "tf_b8_ms": tf_latency(tfm[k], 8),
              "ort_b1_ms": time_calls(lambda z, s=sess[k]: s.run(None, {"x": z}), X[1]),
              "ort_b8_ms": time_calls(lambda z, s=sess[k]: s.run(None, {"x": z}), X[8])}
pc, st = res["PCEL (5 PCDL learners)"], res["Adaptive PCEL distilled network"]
for rt in ("tf", "ort"):
    for b in ("b1", "b8"):
        res.setdefault("speedup_PCEL_over_student", {})[f"{rt}_{b}"] = pc[f"{rt}_{b}_ms"] / st[f"{rt}_{b}_ms"]
print(json.dumps(res, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(__file__), "..", "work", "speed_same_runtime.json"), "w"), indent=1)
