"""Per-cycle runtime for the Adaptive PCEL student (numpy + onnxruntime only).

Each 5-min cycle:
    pmv = rt.forecast(window_raw)          # IPOPT may call rt.session directly for derivatives
    ... controller acts ...
    rt.observe(realised_pmv)               # when the next PMV reading arrives
    if rt.drift: request a re-distilled challenger and shadow it before promotion
"""
import json
import numpy as np
import onnxruntime as ort


class AdaptiveRuntime:
    def __init__(self, onnx_path, config_path, beta=0.1, stale_cycles=6):
        cfg = json.load(open(config_path))
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.fit_min, self.fit_max = np.array(cfg["fit_feature_min"]), np.array(cfg["fit_feature_max"])
        ph = cfg["page_hinkley"]
        self.delta, self.threshold = ph["delta"], ph["threshold"]
        self.beta, self.stale_cycles = beta, stale_cycles
        self.bias, self._pending, self._last_y, self._same = 0.0, None, None, 0
        self._n, self._mean, self._cum, self._min = 0, 0.0, 0.0, 0.0
        self._ood_run, self.drift = 0, False

    def forecast(self, window_raw):
        x = np.asarray(window_raw, dtype=np.float32).reshape(1, 12, 7)
        raw = float(self.session.run(None, {"input_sequence": x})[0][0, 0])
        last = x[0, -1]
        share = np.mean((last < self.fit_min) | (last > self.fit_max))
        self._ood_run = self._ood_run + 1 if share >= 0.5 else 0
        self._pending = raw
        return raw + self.bias

    def observe(self, y):
        if self._pending is None:
            return
        self._same = self._same + 1 if self._last_y is not None and abs(y - self._last_y) < 1e-9 else 0
        self._last_y = y
        if self._same >= self.stale_cycles:      # frozen PMV feed: raise an alarm, do not learn
            self.drift = False
            return
        err = abs(self._pending + self.bias - y)
        self.bias += self.beta * (y - self._pending - self.bias)
        self._n += 1
        self._mean += (err - self._mean) / self._n
        self._cum += err - self._mean - self.delta
        self._min = min(self._min, self._cum)
        self.drift = (self._cum - self._min > self.threshold) or self._ood_run >= 3
