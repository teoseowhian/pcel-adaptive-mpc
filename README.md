# Adaptive PCEL — comfort forecasting for model predictive control

Code for the article:

> Teo, S. H., Wan, M. P., Yang, S. Y., Sreenivasan, S., Shakya, P., & Krishnamoorthy, B. *What makes a comfort forecaster ready for model predictive control? Level, response and speed in adaptive physically consistent ensemble learning.* Submitted to *Building and Environment*.

It contains the baseline forecasters (LSTM, PCDL, PCEL), the Adaptive PCEL pipeline (online Hedge combiner with per-expert bias, regime gating, learned physics penalties with an interventional term, Page–Hinkley drift detection and distillation to a small student network), the multi-seed comparison harness, and the exported Adaptive PCEL predictor used by the MPC.

## Layout

| Folder | Contents |
|---|---|
| `src/` | Original Keras implementations: `lstm.py`, `Pcdl.py` (physically consistent LSTM learners V1–V5), `pcel.py` (ensemble) |
| `notebooks/` | `PCEL_Step11_Adaptive_Self_Learning_Ensemble.ipynb` — the full Adaptive PCEL pipeline; its last cell exports `common_split.pkl` for the harness |
| `harness/` | `run_keras_models.py` (trains LSTM, PCDL, V1–V5, PCEL on the same gap-aware split), `run_saved_student.py` (scores the exported predictor), `compare.py` (pooled metrics, statistical tests, speed), `chart.py` |
| `adaptive_pcel_package/` | Exported student predictor, `model_config.json`, `online_runtime.py` (per-cycle forecast, bias update and drift test) and controller test vectors |
| `results/` | Per-run and summary metrics reported in the paper |
| `data/` | How to obtain the data (not included) |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Tested with Python 3.12, TensorFlow 2.21, PyTorch 2.15 and ONNX Runtime 1.29 on CPU.

## Reproducing the results

1. Obtain the data (see `data/README.md`) and copy the two Excel files into `work/`.
2. Run the notebook from `work/` with `SEED = 42`, then once for each of the other seeds (7, 123, 2026, 99, 11, 21, 31, 41, 51), renaming the output to `common_split_seed<N>.pkl`:
   ```bash
   cd work
   jupyter nbconvert --to notebook --execute ../notebooks/PCEL_Step11_Adaptive_Self_Learning_Ensemble.ipynb --output step11_executed.ipynb
   ```
3. Train and score the baselines (writes `work/keras_seed<N>.pkl`):
   ```bash
   python harness/run_keras_models.py
   ```
4. Score the exported predictor and aggregate everything:
   ```bash
   python harness/run_saved_student.py
   python harness/compare.py
   python harness/chart.py
   ```

## Using the predictor in a controller

```python
from online_runtime import AdaptiveRuntime
rt = AdaptiveRuntime("pmv_forecast_student_raw_input.onnx", "model_config.json")
pmv_hat = rt.forecast(window_raw)   # (12, 7) raw sensor values -> PMV 5 min ahead
rt.observe(measured_pmv)            # bias update and drift test when the reading arrives
if rt.drift:
    ...                             # re-distil a challenger and shadow it before promotion
```

## Licence and citation

MIT licence (see `LICENSE`). Please cite the article above; citation metadata are in `CITATION.cff`.
