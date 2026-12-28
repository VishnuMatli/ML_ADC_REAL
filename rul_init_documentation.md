# Documentation: `rul_init.py`

## 1. Overview

This script performs **bearing health monitoring** (a proxy for Remaining Useful Life estimation) on XJTU-SY bearing vibration data. The pipeline is:

1. Load CSV vibration files from a folder.
2. Compute the **Root Mean Square (RMS)** amplitude per file → degradation trend.
3. Normalize the trend to `[0, 1]` and slice it into overlapping sliding windows.
4. Pass windows through a **Recurrent Denoising Autoencoder (RDAE)** (two stacked LSTMs encoder + two LSTMs decoder) to extract a denoised **Health Indicator (HI)**.
5. Apply **Fuzzy C-Means (FCM)** clustering to label degradation stages (Healthy / Initial Degradation / Rapid Degradation).
6. Use brute-force variance-based segmentation to pinpoint onset minutes of each stage.

---

## 2. Line-by-Line Explanation

### Imports & dataset setup (lines 1–10)

| Lines | Code | Explanation |
|-------|------|-------------|
| 1 | `from pathlib import Path` | Filesystem path handling. |
| 2 | `import numpy as np` | Numerical array operations. |
| 3 | `import matplotlib.pyplot as plt` | Plotting. |
| 4–5 | `import torch` / `from torch import nn` | PyTorch tensors and neural network modules. |
| 7 | `Folder = Path(".../Bearing1_3")` | Path to the specific bearing dataset folder (active). |
| 8–10 | Commented-out `Folder` lines | Alternative dataset folders for other bearings / conditions. |

### File listing & signal reading (lines 12–22)

| Lines | Code | Explanation |
|-------|------|-------------|
| 12–13 | `files = sorted(Folder.glob("*.csv"), key=lambda f: int(f.stem))` | Collects all CSV files and sorts them numerically by filename stem (time order). |
| 16–17 | `def read_signal(path): ... np.loadtxt(...)` | Reads a single CSV vibration signal, skipping the header row and taking column 0. |
| 19–21 | `first` / `last` / `print("Samples per file...")` | Reads the first and last files and prints the number of samples per file. |

### RMS feature extraction (lines 23–47)

| Lines | Code | Explanation |
|-------|------|-------------|
| 24–26 | `def rms(x): x=x-x.mean(); return np.sqrt(np.mean(x**2))` | Removes sensor DC offset, then computes RMS = average vibration strength. |
| 28–42 | Loop over files | Computes RMS for every CSV, updates a live plot every 5 files (or at the end). |
| 45 | `values = np.array(values)` | Converts the RMS list to a NumPy array. |
| 46–47 | `print(...)`, `plt.show()` | Prints first and max RMS values; displays the final RMS trend plot. |

### Normalization & windowing (lines 49–68)

| Lines | Code | Explanation |
|-------|------|-------------|
| 50 | `x = (values - values.min()) / (values.max() - values.min())` | Min-max scales the RMS trend into range `[0, 1]`. |
| 53–54 | `WIN=20`; `windows = np.array([x[i:i+WIN] ...])` | Creates overlapping sliding windows of 20 consecutive points. |
| 56–57 | Prints scaled range and window shape. |
| 60–68 | Plots windows at indices 0, 80, and last | Visualizes the degradation progression from healthy to failure. |

### Untrained LSTM demonstration (lines 71–95)

| Lines | Code | Explanation |
|-------|------|-------------|
| 71 | `torch.manual_seed(0)` | Sets random seed for reproducibility. |
| 74 | `X = torch.tensor(windows...).unsqueeze(-1)` | Converts windows to a float32 tensor of shape `(num_windows, 20, 1)` — batch, time steps, features. |
| 78–79 | Defines two LSTM layers: `LSTM(1→400)` then `LSTM(400→200)`, `batch_first=True`. |
| 82–85 | Forward pass through both LSTMs and prints hidden-state shapes. |
| 88–95 | Heatmap of hidden-state activations (`h1[80]`) for window 80 — visualizes what the encoder compresses. |

### RDAE model definition (lines 97–123)

| Lines | Code | Explanation |
|-------|------|-------------|
| 98–113 | `class RDAE(nn.Module)` | **Encoder:** `LSTM(1→400)` → `LSTM(400→200)` → `Linear(200→100)` latent layer with ReLU.<br>**Decoder:** `Linear` latent → `LSTM(100→200)` → `LSTM(200→400)` → `Linear(400→1)` output.<br>**Dropout:** `0.52` after encoder, `0.23` after decoder to reduce overfitting. |
| 116–122 | `forward(x)` | Encodes input to latent `z`, decodes back to reconstructed sequence, applies `sigmoid` to keep output in `[0, 1]`. |

### Denoising forward pass & plot (lines 125–143)

| Lines | Code | Explanation |
|-------|------|-------------|
| 125–126 | `def add_noise(x): ... clamp(0,1)` | Adds Gaussian noise (std 0.05) to simulate sensor noise; clamps to `[0,1]`. |
| 129–131 | Instantiates `RDAE`, creates noisy input, runs one forward pass (untrained weights). |
| 134–143 | Plots clean vs. noisy vs. reconstructed output for window 80. |

### Training setup & loop (lines 145–197)

| Lines | Code | Explanation |
|-------|------|-------------|
| 146 | `optimizer = torch.optim.Adam(..., lr=0.001)` | Adam optimizer. |
| 147 | `loss_fn = nn.BCELoss()` | Binary cross-entropy loss (treats normalized signal as a probability-like reconstruction target). |
| 154–194 | **Commented-out** training loop | 150 epochs, shuffled batches of 56, denoising objective (reconstruct clean from noisy), live loss + reconstruction plots every 5 epochs. |
| 196 | `torch.save(model.state_dict(), "rdae1.pt")` | Saves trained weights (inside the commented block). |

### Loading weights & health indicator extraction (lines 199–221)

| Lines | Code | Explanation |
|-------|------|-------------|
| 199 | `model.load_state_dict(torch.load("rdae1.pt"))` | Loads pre-trained RDAE weights from disk. |
| 201–203 | `model.eval()`; `rebuilt = model(X).squeeze(-1).numpy()` | Reconstruction of all windows in inference mode (no gradients). |
| 205 | `trend = np.concatenate([rebuilt[0], rebuilt[1:,-1]])` | Stitches a full-length trend: first window entirely, then the last time-step of each subsequent window. |
| 207 | `print("Mean absolute error: ...")` | MAE between reconstructed trend and original normalized RMS `x`. |
| 209–210 | Normalizes trend to `[0,1]` and saves as `hi.npy`. |
| 212–221 | Plots original RMS vs. RDAE Health Indicator. |

### FCM clustering (lines 223–270)

| Lines | Code | Explanation |
|-------|------|-------------|
| 224 | `C, m, eps = 3, 2.0, 0.3` | 3 clusters, fuzziness `m=2`, Gaussian kernel width `eps=0.3`. |
| 225–226 | `y = hi`; `centers = [0.0, 0.5, 1.0]` | Input is the health indicator; cluster centers initialized at healthy/mid/failure. |
| 227–263 | FCM iteration loop (max 100) | Computes Gaussian kernel similarities → distances → fuzzy membership matrix `U` → updates cluster centers → checks convergence (`shift < 1e-5`). Plots stage labels and membership probabilities live. |
| 265–268 | Prints final centers and the time interval (minute range) for each cluster. |

### Degradation-stage segmentation (lines 272–308)

| Lines | Code | Explanation |
|-------|------|-------------|
| 272–274 | `def cost(segment)` | Segment cost = `len × log(variance + 1e-5)`; low when points in a block behave alike (homogeneous stage). |
| 276–284 | Brute-force search over cut points `a` and `b` | Healthy needs ≥22 points; other stages need ≥5 points. Minimizes total cost across three segments. |
| 286–287 | Prints onset minutes for initial and rapid degradation. |
| 289–308 | Plots the three identified stages with vertical dashed onset lines. |

---

## 3. Alternative ML Models

| Model | How it would be applied here | Limitations |
|-------|------------------------------|-------------|
| **1D-CNN** | Raw vibration windows → local feature maps → health indicator / RUL regression. | Needs lots of data; poor at capturing very long-term temporal dependencies; harder to interpret than RMS trend. |
| **GRU / Simple RNN** | Replace LSTM in the RDAE encoder-decoder. | GRUs are faster but slightly less expressive on very long sequences; vanilla RNNs suffer vanishing gradients. |
| **Transformer / Self-Attention** | Sequence-to-sequence reconstruction or regression on windowed RMS. | Data-hungry; computationally expensive (O(L²)); overkill for small bearing datasets; needs positional encoding. |
| **Variational Autoencoder (VAE)** | Probabilistic denoising autoencoder; latent space used as health indicator. | Harder to train (KL term balancing); reconstruction can be blurry; more hyperparameters. |
| **K-Means / GMM** | Replace FCM for clustering the health indicator into stages. | K-Means assumes hard spherical clusters; GMM needs covariance estimation and can overfit with small N; neither gives fuzzy membership. |
| **Hidden Markov Model (HMM)** | Model degradation as hidden states (healthy → degraded → failed) over the HI sequence. | Assumes Markov property (memoryless transitions); sensitive to initialization; not ideal for continuous RUL. |
| **Change-Point Detection (CPD / PELT)** | Replace brute-force segmentation with statistically principled cut-point detection. | Requires choosing a penalty parameter; assumes segment distributions; not directly fuzzy. |
| **XGBoost / LightGBM** | Handcrafted features (RMS, kurtosis, crest factor, skewness) per file → regression to RUL or classification of stage. | Loses raw temporal dynamics; needs careful feature engineering; tree ensembles don't model sequences natively. |
| **TCN (Temporal Convolutional Network)** | Dilated causal convolutions over the RMS trend for long-range dependencies. | Less common in bearing literature; tuning dilation/kernel sizes required. |

---

## 4. Limitations of the Implemented Model

1. **No actual RUL regression** — The script produces a *Health Indicator* and degradation stages, but never predicts remaining cycles/time-to-failure.
2. **BCE + sigmoid mismatch** — The output is `sigmoid` (0–1) paired with `BCELoss`, which treats each time step like a binary probability rather than a continuous amplitude; MAE/MSE would be more natural for signal reconstruction.
3. **Training code is commented out** — The model loads pre-saved weights (`rdae1.pt`); if that file is missing, the script cannot train from scratch in its current state.
4. **Hardcoded paths** — `Folder` points to one specific bearing (`Bearing1_3`); reusing on other bearings requires manual edits.
5. **Small, single-bearing demo** — Only one bearing folder is processed; no train/validation/test split, no cross-bearing generalization check.
6. **Fixed hyperparameters** — Window size `WIN=20`, FCM clusters `C=3`, fuzziness `m=2.0`, kernel `eps=0.3`, segmentation minimum lengths (22 / 5 / 4) are all hardcoded.
7. **Brute-force segmentation is O(N²)** — Trying every `(a, b)` pair is fine for short trends but scales poorly to long-running assets.
8. **No uncertainty quantification** — Point estimates only; no confidence intervals on the HI, stage onsets, or RUL.
9. **Sensor-specific** — Assumes single-column CSV vibration data; multi-channel or different sampling rates would need preprocessing changes.
10. **No baseline comparison** — Performance of the RDAE+FCM pipeline is not compared against simpler baselines (e.g., raw RMS thresholding).

---

**Bottom line:** `rul_init.py` is a neat end-to-end demo of turning raw bearing vibration into a denoised health indicator via an LSTM-based Recurrent Denoising Autoencoder, then labeling degradation stages with FCM and locating stage onsets with variance-based segmentation. It is best suited as a prototype/template rather than a production RUL system.