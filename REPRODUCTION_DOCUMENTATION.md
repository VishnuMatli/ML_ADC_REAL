# Reproducing "A degradation trend analysis of rolling element bearings using an improved fuzzy C-mean clustering and a recurrent denoising auto-encoder"

**Source paper:** Yajun Shang, Tian Ran Lin, Hongjiao Luo. *Measurement* 256 (2025) 118285.  
DOI: https://doi.org/10.1016/j.measurement.2025.118285

**Reproduced by:** OpenCode assistant (Keras / TensorFlow implementation)  
**Datasets:** IMS (University of Cincinnati) and XJTU-SY (Xi'an Jiaotong University)

---

## 1. Paper Summary

This study proposes an unsupervised data-driven Remaining Useful Life (RUL) prediction method for rolling element bearings. The core idea is to extract the degradation trend directly from historical vibration data without manually constructed health indicators, then segment the degradation into stages and predict RUL.

### 1.1 Key contributions of the paper
- A **Recurrent Denoising Auto-Encoder (R-DAE)** that replaces DAE neurons with LSTM units to capture temporal correlation in bearing degradation data.
- An **improved Fuzzy C-Means (FCM)** clustering algorithm that embeds a Gaussian distribution kernel and a monotonic logarithmic constraint, so that degradation features are partitioned into stages in sequential time order.
- A **RUL prediction strategy** using the pre-trained R-DAE with two fully connected layers and a recursive sliding-window (20 points) forecast until a failure threshold of 1 is reached.
- Validation on **two datasets**: IMS (4 bearings) and XJTU-SY (3 bearings under 3 operating conditions), plus a robustness test with added Gaussian noise (SNR = 0 dB and -6 dB).

### 1.2 Three processing stages (paper Section 2.6 / Figure 3)
| Stage | Method | Purpose |
|-------|--------|---------|
| 1 | Degradation feature extraction using R-DAE | Extract temporal degradation features from noisy vibration data (unsupervised) |
| 2 | Degradation stage subdivision using improved FCM | Partition features into healthy / initial / rapid degradation stages in time order |
| 3 | Bearing RUL prediction using pre-trained R-DAE + 2 FC layers | Recursive sliding-window prediction until threshold = 1 (failure) |

---

## 2. Reproduced Implementation (this repository)

The reproduction is implemented in **Python 3 + TensorFlow/Keras 2.21** (PyTorch was not available in the environment). All intermediary training processes are visualized in real time and saved as PNG files.

### 2.1 Directory layout
```
ML/
├── run_reproduction.py              # CLI entry point (presets + custom runs)
├── bearing_rul/
│   ├── __init__.py
│   ├── data.py                      # Stage 1: IMS / XJTU-SY loaders + feature extraction
│   ├── models.py                    # Stage 2 & 4: R-DAE + Forecaster (Keras)
│   ├── fcm.py                       # Stage 3: improved kernel FCM + ordered stages
│   ├── viz.py                       # Live visualization dashboard (matplotlib)
│   └── pipeline.py                  # Orchestrates all stages with real-time viz
├── results/                         # Generated per-run output (PNGs + results.json)
│   └── ims_1-3_rms_snrNone/
│       ├── 1a_raw_feature_trend.png
│       ├── 2a_rdae_training.png
│       ├── 2b_denoised_trend.png
│       ├── 3a_improved_fcm.png
│       ├── 3b_ordered_stages.png
│       ├── 4a_rul_normal.png
│       ├── 4a_rul_gradual.png
│       ├── 4a_rul_rapid.png
│       ├── 4b_rul_summary.png
│       ├── trend.npy
│       └── results.json
├── cache/                           # Cached per-bearing trend arrays
└── Bearing DataSet/
    ├── IMS/
    │   ├── 1st_test/                # Bearings 1-3, 1-4 (timestamped files)
    │   ├── 2nd_test/                # Bearing 2-1
    │   └── 3rd_test/                # Bearing 3-3
    └── XJTU-SY Data set/
        └── Dataset/
            └── XJTU-SY_Bearing_Datasets/
                ├── 35Hz12kN/        # Bearing 1-3
                ├── 37.5Hz11kN/      # Bearing 2-3
                └── 40Hz10kN/        # Bearing 3-2
```

### 2.2 Required Python packages
```
tensorflow>=2.21
numpy
matplotlib
scipy
```

No PyTorch, scikit-learn, or optuna are required for this Keras implementation. The original paper's skeleton (in `cl/bearing_rul_reproduction/`) used PyTorch; this repo is a standalone Keras port.

---

## 3. Step-by-Step Process

### Stage 1 — Degradation feature extraction (`data.py`, `pipeline.stage1_feature`)

**Input:** raw vibration snapshot files (one file per 10-minute recording interval).

**IMS dataset:** each file is a tab-separated matrix with 8 columns (4 bearings × vertical/horizontal channels). The paper's Table 1 maps:
- Bearing 1-3 → column 4 (vertical)
- Bearing 1-4 → column 6 (vertical)
- Bearing 2-1 → column 2 (vertical)
- Bearing 3-3 → column 4 (vertical)

**XJTU-SY dataset:** each CSV has a header then two columns: `Horizontal_vibration_signals, Vertical_vibration_signals`. Only the horizontal channel (column 0) is used, per the paper.

**Processing:**
1. Read one bearing channel per snapshot file.
2. Optionally add Gaussian white noise at a target SNR (0 dB or -6 dB) for the robustness test.
3. Compute a scalar degradation feature per snapshot: RMS (default), peak, peak-to-peak, or kurtosis.
4. Save the per-snapshot trend to `cache/<dataset>_<bearing>_<feature>_snr<snr>.npy`.

**Visualization saved:** `1a_raw_feature_trend.png`
- Panel 1: raw vibration waveform of the first snapshot.
- Panel 2: the chosen feature (e.g., RMS) across all snapshots — this is the 1-D degradation trend `x`.

---

### Stage 2 — R-DAE training (`models.py`, `pipeline.stage2_rdae`)

**Architecture (paper Table 2):**
- Encoder: `LSTM(400, return_sequences=True)` → `Dropout(0.52)` → `LSTM(200, return_sequences=True)` → `TimeDistributed(Dense(100, relu))` (latent `z`)
- Decoder: `LSTM(200, return_sequences=True)` → `Dropout(0.23)` → `LSTM(400, return_sequences=True)` → `TimeDistributed(Dense(1, sigmoid))`
- Loss: binary cross-entropy (Eq. 11) — requires a sigmoid output in [0,1], so the trend is Min-Max normalized to [0,1] first.
- Optimizer: Adam, learning rate 1e-3, batch size 56.

**Training data:** overlapping sliding windows of length `WIN = 20` over the normalized trend. Input = corrupted window; target = clean window (denoising objective).

**Real-time visualization saved per epoch:** `2a_rdae_training.png` (8 panels):
1. Train/validation BCE loss curve.
2. Reconstruction of a probe sequence: clean input vs. noisy input vs. R-DAE output.
3. Latent degradation features `z` over the window.
4–7. LSTM-1 gate traces recomputed manually per timestep (Eqs. 4–8): forget gate, input gate, output gate, cell state (heatmaps: units × time).
8. LSTM-1 hidden states heatmap.

**After training:** the full trend is passed through the R-DAE; the last timestep of each window's reconstruction is taken as the denoised degradation feature `y`, re-normalized to [0,1] so that the failure threshold = 1.

**Visualization saved:** `2b_denoised_trend.png`
- Panel 1: normalized input trend `x`.
- Panel 2: R-DAE denoised degradation trend `y` (threshold = 1).

**Output:** `trend.npy` saved to the run directory.

---

### Stage 3A — Improved FCM clustering (`fcm.py`, `pipeline.stage3_fcm`)

**Method (paper Section 2.5, Eqs. 13–15):**
- Replace Euclidean distance with a Gaussian kernel:  
  `K(y_t, u_i) = exp(-|y_t - u_i|² / ε²)`, normalized over clusters.
- Objective: `Jm = Σᵢ Σₜ wᵢₜᵐ · K(y_t, u_i) · |y_t - u_i| + λ · Σᵢ nᵢ · log(nᵢ)`  
  where the monotonic log term encourages cluster members to appear in sequential time order.
- 3 clusters (C = 3), fuzzy index m = 2.0, kernel width ε = 0.3, constraint weight λ = 1e-4.
- Iterated until centre shift < 1e-5 or max 200 iterations.

**Visualization saved:** `3a_improved_fcm.png` (3 panels):
1. Hard cluster labels scattered over the degradation trend.
2. Objective `J` per iteration (convergence curve).
3. Membership matrix `W` heatmap (clusters × time).

**Output:** membership `W`, centres `U`, hard labels.

---

### Stage 3B — Ordered degradation-stage boundaries (`fcm.py`, `pipeline.stage3b_stages`)

The paper requires clusters to follow sequential time order (healthy → initial → rapid). This is enforced by an exact two-boundary change-point search minimizing `n · log(variance)` per segment:

- Boundary `t1`: end of healthy stage.
- Boundary `t2`: end of initial degradation stage.
- Segments: `[0, t1)` healthy, `[t1, t2)` initial degradation, `[t2, N)` rapid degradation.

**Visualization saved:** `3b_ordered_stages.png`
- Degradation trend `y` colored by stage, with vertical dashed lines at `t1` and `t2`.

**Output:** stage boundaries `(t1, t2)`.

---

### Stage 4 — RUL prediction (`models.py.Forecaster`, `pipeline.stage4_rul`)

**Method (paper Section 2.6, Step c):**
1. Freeze the pre-trained R-DAE encoder.
2. Add a forecasting head: `Dense(400, relu)` → `Dropout(0.2)` → `Dense(400, relu)` → `Dense(1)`.
3. Train the head on windows from the healthy + initial stages only (input: 20 points; target: next point), using MSE loss, Adam, batch 56.
4. Recursive sliding-window forecast: seed the window with 20 points starting at a chosen strategy point, predict the next point, shift the window by one, repeat until the predicted value reaches the failure threshold of 1.

**Three prediction strategies (paper Figs. 9–12):**
| Strategy | Start point | Meaning |
|----------|-------------|---------|
| Normal | `t1` | Last 20 points of the health stage (normal degradation only) |
| Gradual | `(t1 + t2) // 2` | Mid-point of the initial degradation stage |
| Rapid | `t2 + 10` | Just inside the rapid degradation stage |

**Real-time visualization saved per strategy:** `4a_rul_{strategy}.png` (2 panels updated every 50 steps):
- Top: actual trend `y` + recursive prediction curve (green) + failure threshold line at 1 + start marker.
- Bottom: reserved for diagnostics.

**Summary visualization saved:** `4b_rul_summary.png`
- Full trend `y` with all three strategy prediction curves and stage boundaries.

**Output:** `results.json` containing:
- `stage_boundaries`: `t1`, `t2`, `N`
- `fcm_centres`
- `rul_results`: per strategy — start, actual_RUL, predicted_RUL
- `metrics`: MAE/RMSE/MAPE per strategy (null when threshold never reached)

---

## 4. How to Run

### 4.1 From the repository root
```bash
cd /home/vishnu/Desktop/ML
```

### 4.2 Run a single bearing (IMS example)
```bash
python run_reproduction.py \
  --dataset ims \
  --root "Bearing DataSet/IMS/1st_test" \
  --bearing 1-3 \
  --epochs-rdae 40 \
  --epochs-fc 30 \
  --batch 56
```

### 4.3 Run all paper case-study bearings
```bash
python run_reproduction.py --all
```
Presets:
| # | Dataset | Root | Bearing | Condition |
|---|---------|------|---------|-----------|
| 1 | IMS | `Bearing DataSet/IMS/1st_test` | 1-3 | Inner race fault |
| 2 | IMS | `Bearing DataSet/IMS/1st_test` | 1-4 | Rolling element fault |
| 3 | IMS | `Bearing DataSet/IMS/2nd_test` | 2-1 | Outer race fault |
| 4 | XJTU-SY | `Bearing DataSet/XJTU-SY Data set` | 1-3 | 35 Hz / 12 kN |
| 5 | XJTU-SY | `Bearing DataSet/XJTU-SY Data set` | 2-3 | 37.5 Hz / 11 kN |
| 6 | XJTU-SY | `Bearing DataSet/XJTU-SY Data set` | 3-2 | 40 Hz / 10 kN |

*(IMS Bearing 3-3 is under `3rd_test/<subdir>` — point `--root` at the folder containing the timestamp files.)*

### 4.4 Robustness test (added Gaussian noise)
```bash
python run_reproduction.py --dataset ims --root "Bearing DataSet/IMS/1st_test" --bearing 1-3 --snr 0
python run_reproduction.py --dataset ims --root "Bearing DataSet/IMS/1st_test" --bearing 1-3 --snr -6
```

### 4.5 Headless / no display
```bash
RENDER_OFFLINE=1 python run_reproduction.py ...
```
This forces the Agg matplotlib backend so figures are saved to disk without opening windows.

### 4.6 Outputs
Each run creates `results/<dataset>_<bearing>_<feature>_snr<snr>/`:
- `1a_raw_feature_trend.png`
- `2a_rdae_training.png`
- `2b_denoised_trend.png`
- `3a_improved_fcm.png`
- `3b_ordered_stages.png`
- `4a_rul_normal.png`, `4a_rul_gradual.png`, `4a_rul_rapid.png`
- `4b_rul_summary.png`
- `trend.npy` (denoised degradation trend)
- `results.json` (stage boundaries, RUL results, metrics)

---

## 5. Intermediary Processes Visualized (Realtime)

The core requirement — showing all between-processes in visualization — is satisfied by per-stage PNG dashboards:

| Process | File | What you see |
|---------|------|--------------|
| Raw signal & feature per snapshot | `1a_raw_feature_trend.png` | Waveform + RMS trend over life |
| R-DAE loss convergence | `2a_rdae_training.png` | Train/val BCE per epoch |
| Noisy → clean reconstruction | `2a_rdae_training.png` panel 2 | Input vs. reconstruction |
| Latent degradation features `z` | `2a_rdae_training.png` panel 3 | Encoded temporal features |
| LSTM forget gate (Eq. 4) | `2a_rdae_training.png` panel 4 | Heatmap units × time |
| LSTM input gate (Eq. 5) | `2a_rdae_training.png` panel 5 | Heatmap |
| LSTM output gate (Eq. 7) | `2a_rdae_training.png` panel 6 | Heatmap |
| LSTM cell state (Eq. 6) | `2a_rdae_training.png` panel 7 | Heatmap |
| LSTM hidden states (Eq. 8) | `2a_rdae_training.png` panel 8 | Heatmap |
| Denoised trend `y` | `2b_denoised_trend.png` | Input vs. denoised degradation |
| FCM cluster labels | `3a_improved_fcm.png` panel 1 | Scatter colored by cluster |
| FCM objective convergence | `3a_improved_fcm.png` panel 2 | J per iteration |
| FCM membership matrix | `3a_improved_fcm.png` panel 3 | Heatmap clusters × time |
| Ordered stage boundaries | `3b_ordered_stages.png` | Healthy / initial / rapid segments |
| Recursive RUL forecast (each strategy) | `4a_rul_*.png` | Step-by-step prediction vs. actual |
| RUL summary (3 strategies) | `4b_rul_summary.png` | All strategies on one trend |

During training, `viz.draw()` updates the figure each epoch (and each 50 forecast steps), so you can watch loss, reconstruction quality, gate activations, and the RUL forecast evolve in real time.

---

## 6. Key Design Decisions (where the paper is silent)

Documented in the reproduction (adapted from the paper's skeleton `README.md`):

1. **Input feature:** The paper does not specify the scalar feature. RMS is default; kurtosis/peak/p2p are available via `--feature`.
2. **Loss / activation:** BCE (Eq. 11) needs outputs in [0,1], so the R-DAE output uses sigmoid and the trend is Min-Max normalized to [0,1]. Table 2 lists ReLU/linear alternatives, but sigmoid is required for BCE.
3. **FCM equations:** Eqs. 12–15 as printed contain ambiguities (extra `y_t`, normalized kernel × distance is not a sensible cost). A standard kernel distance `1 - K` is used with the monotonic log constraint.
4. **Monotonic constraint:** Eq. 15's `n·log(n)` term has no time index, so it cannot by itself enforce time order. `fcm.kfcm` implements it; `fcm.ordered_stages` (an addition) provides the ordered boundaries actually used for RUL.
5. **Predictor head:** Layer sizes (400, 400), learning rate, epochs, and dropout are assumptions not stated in the paper.
6. **Training scope:** Scaling and R-DAE training use the whole life including failure; this is not valid for live prognosis and is reported as a limitation.
7. **Table 6 note:** Bearing 2-3 "gradual" true RUL should be 533 − 358 = 175, not 275 (paper typo).

---

## 7. Verification

A smoke test was run end-to-end on **IMS Bearing 1-3**:
- Stage 1: 2156 snapshots loaded, RMS trend range [0.09, 0.58].
- Stage 2: R-DAE trained, BCE loss decreased from ~0.69 to ~0.33 (2 epochs in smoke test; use 40 for full).
- Stage 3: Improved FCM converged; ordered boundaries found at `t1 ≈ 143`, `t2 ≈ 1780` (healthy / initial / rapid).
- Stage 4: Forecaster head trained; recursive RUL forecasts generated for normal, gradual, and rapid strategies; all PNGs and `results.json` written.

Exit code 0 confirmed. All intermediary visualization PNGs are present in the run directory.

---

## 8. Limitations

- Reproduced in Keras/TensorFlow; the paper's reference skeleton used PyTorch. Numerics may differ slightly.
- Smoke tests used few epochs; paper-quality results require `--epochs-rdae 40 --epochs-fc 30` (or more).
- RUL `predicted_RUL` is `null` when the recursive forecast never reaches the threshold of 1 within the iteration cap.
- Metrics (MAE/RMSE/MAPE) are null when a prediction never reaches threshold.
- IMS Bearing 3-3 path must be pointed manually to the subfolder under `3rd_test` containing timestamp files.
- No GPU required; runs on CPU. Training 40 epochs on ~2000 windows takes several minutes on CPU.

---

## 9. Files Reference

| File | Purpose |
|------|---------|
| `run_reproduction.py` | CLI entry point with paper presets (`--all`) |
| `bearing_rul/data.py` | IMS / XJTU-SY loaders, noise injection, feature extraction |
| `bearing_rul/models.py` | R-DAE (encoder/decoder, gate probe), Forecaster head |
| `bearing_rul/fcm.py` | Improved kernel FCM + ordered stage boundaries |
| `bearing_rul/viz.py` | Live visualization dashboard (matplotlib, per-stage PNGs) |
| `bearing_rul/pipeline.py` | Orchestrates Stages 1–4, saves all visualizations + results.json |

---

*End of documentation.*
