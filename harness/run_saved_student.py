"""Score the saved Adaptive PCEL package (ONNX student + online_runtime.py) on the common test windows."""
import os, sys, json, time, pickle
import numpy as np, onnxruntime as ort

PKG = os.environ.get("PCEL_PACKAGE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adaptive_pcel_package"))
sys.path.insert(0, PKG)
from online_runtime import AdaptiveRuntime

split = pickle.load(open(os.path.join(os.path.dirname(__file__), "..", "work", "common_split.pkl"), "rb"))
W, PERT = split["W"], split["perturbed"]
fmin, frng = split["feat_min"], split["feat_range"]
raw = lambda Xs: (Xs * frng + fmin).astype(np.float32)

sess = ort.InferenceSession(os.path.join(PKG, "pmv_forecast_student_raw_input.onnx"), providers=["CPUExecutionProvider"])
run = lambda Xr: sess.run(None, {"input_sequence": Xr})[0].ravel()

# check against the package's own controller test vectors
tv = json.load(open(os.path.join(PKG, "controller_test_vectors.json")))
print("test vector keys:", list(tv)[:5] if isinstance(tv, dict) else type(tv))

out = {"static": {}, "online": {}, "resp": {}}
for s in ["tune", "oct2", "oct8"]:
    out["static"][s] = run(raw(W[s]["X"]))
    out["resp"][s] = {k: run(raw(PERT[s][k])) - out["static"][s] for k in ["cooling", "offcoil", "rh"]}

# prequential online bias, streaming 2 Oct then 8 Oct with one runtime (as Step 11 does)
rt = AdaptiveRuntime(os.path.join(PKG, "pmv_forecast_student_raw_input.onnx"), os.path.join(PKG, "model_config.json"))
for s in ["oct2", "oct8"]:
    preds = []
    for xw, y in zip(raw(W[s]["X"]), W[s]["y"]):
        preds.append(rt.forecast(xw)); rt.observe(float(y))
    out["online"][s] = np.array(preds)

def lat(batch):
    x = raw(W["oct2"]["X"][:batch]); run(x); ts = []
    for _ in range(300):
        t = time.perf_counter(); run(x); ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))
out["speed"] = (lat(1), lat(8))
pickle.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "work", "saved_student.pkl"), "wb"))
print("speed ms (batch1, batch8):", out["speed"])
