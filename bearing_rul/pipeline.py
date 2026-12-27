"""End-to-end reproduction pipeline: R-DAE -> improved FCM -> RUL prediction.

Every intermediary process is visualized and saved to PNG in real time.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from data import load_trend
from models import RDAE, Forecaster, WIN, sliding_windows
from fcm import kernel_fcm, ordered_stages
from viz import Viz, multi_line

tf.get_logger().setLevel("ERROR")
np.set_printoptions(suppress=True)


# ------------------------------------------------------------------ stage 1
def stage1_feature(dataset, root, bearing, feature, snr_db, viz, cache_dir):
    """1) Load raw vibration -> degradation feature per snapshot (viz)."""
    print("\n=== STAGE 1: degradation feature extraction ===")
    trend = load_trend(dataset, root, bearing, feature=feature,
                       snr_db=snr_db, cache_dir=cache_dir)

    ax = viz.stage("1a_raw_feature_trend", 2, 1)
    # raw signal of first snapshot for reference
    from data import list_files, read_signal, feature_of
    files = list_files(dataset, root, bearing)
    first = read_signal(dataset, files[0], bearing)
    t = np.arange(len(first))
    viz.line(ax[0], first, f"Raw vibration snapshot 0 ({files[0].name})",
             color="C0")
    viz.line(ax[1], trend, f"{feature.upper()} per snapshot (N={len(trend)})",
             color="C1")
    viz.draw(); viz.save()
    print(f"  trend: {len(trend)} snapshots, range [{trend.min():.4f}, {trend.max():.4f}]")
    return trend


# ------------------------------------------------------------- stage 2: R-DAE
class _LiveCallback(tf.keras.callbacks.Callback):
    def __init__(self, viz, rdae, x_probe, every=1):
        super().__init__()
        self.viz = viz
        self.rdae = rdae
        self.x_probe = x_probe
        self.every = every
        self.train_loss, self.val_loss = [], []

    def on_epoch_end(self, epoch, logs=None):
        self.train_loss.append(float(logs.get("loss", np.nan)))
        self.val_loss.append(float(logs.get("val_loss", np.nan)))
        if epoch % self.every != 0 and epoch != len(self.train_loss) - 1:
            return
        ax = self.viz.axes
        # (0) loss curve
        self.viz.line(ax[0], self.train_loss, f"Train BCE (epoch {epoch+1})", color="C0")
        if self.val_loss:
            ax[0].plot(self.val_loss, color="C1", label="val")
            ax[0].legend(fontsize=7)
        ax[0].set_xlabel("epoch"); ax[0].grid(alpha=0.25)
        # (1) reconstruction of probe
        rec = self.rdae.model.predict(self.x_probe[None, :, :], verbose=0)[0, :, 0]
        self.viz.line(ax[1], self.x_probe[:, 0], "Clean input", color="C0", lw=1.0)
        noisy = self.x_probe[:, 0] + 0.05 * np.random.randn(len(self.x_probe))
        ax[1].plot(noisy, "x", color="C2", ms=3, label="noisy input", alpha=0.6)
        ax[1].plot(rec, color="C1", lw=1.2, label="reconstructed")
        ax[1].set_title(f"Reconstruction (epoch {epoch+1})")
        ax[1].legend(fontsize=7); ax[1].grid(alpha=0.25)
        # (2) latent features z over time
        z, h1 = self.rdae.encode(self.x_probe[None, :, :])
        self.viz.line(ax[2], z[0, :, 0], "Latent z[0] over window", color="C3", lw=1.0)
        ax[2].set_title("Encoded degradation features z")
        ax[2].grid(alpha=0.25)
        # (3) LSTM-1 gate traces (manual recompute, Eqs. 4-8)
        gates = self.rdae.probe_gates(self.x_probe[:, :1], n_units=40)
        self.viz.heat(ax[3], gates["forget"].T, "LSTM-1 forget gate (units x time)")
        self.viz.heat(ax[4], gates["input"].T, "LSTM-1 input gate")
        self.viz.heat(ax[5], gates["output"].T, "LSTM-1 output gate")
        # (4) hidden-state heatmap
        self.viz.heat(ax[6], h1[0, :, :40].numpy().T, "LSTM-1 hidden states")
        # (5) cell-state heatmap
        self.viz.heat(ax[7], gates["cell"].T, "LSTM-1 cell state")
        self.viz.draw()


def stage2_rdae(trend, viz, epochs=40, batch_size=56, hp=None):
    """2) Train R-DAE on windows of the degradation trend (live viz)."""
    print("\n=== STAGE 2: R-DAE training (feature extraction + denoising) ===")
    hp = hp or {}
    h1 = hp.get("h1", 400); h2 = hp.get("h2", 200); z = hp.get("z", 100)
    p_enc = hp.get("p_enc", 0.52); p_dec = hp.get("p_dec", 0.23); lr = hp.get("lr", 1e-3)

    # Normalize trend to [0,1] so BCE (sigmoid output) is valid (Eq. 11).
    lo, hi = trend.min(), trend.max()
    x = (trend - lo) / (hi - lo + 1e-12)

    X = sliding_windows(x, WIN)                      # (N, WIN, 1)
    N = len(X)
    n_val = max(1, N // 10)
    idx = np.random.default_rng(0).permutation(N)
    tr_idx, va_idx = idx[n_val:], idx[:n_val]
    X_tr, X_va = X[tr_idx], X[va_idx]
    print(f"  windows: train={len(X_tr)}, val={len(X_va)}, WIN={WIN}")

    rdae = RDAE(h1=h1, h2=h2, z=z, p_enc=p_enc, p_dec=p_dec, lr=lr)

    # probe sequence for live viz (last 10% of data)
    probe = X[int(N * 0.9)]
    cb = _LiveCallback(viz, rdae, probe, every=max(1, epochs // 10))

    ax = viz.stage("2a_rdae_training", 4, 2, figsize=(12, 10))
    cb.viz = viz  # ensure axes exist
    hist = rdae.fit(X_tr, X_tr, X_va, X_va, epochs=epochs, batch_size=batch_size,
                    callbacks=[cb], verbose=1)
    viz.save()

    # --- denoise the full trend -> degradation features y in [0,1]
    denoised = rdae.model.predict(X, verbose=0)[:, -1, 0]  # last timestep recon
    y = np.r_[denoised[0], denoised]                       # align like skeleton
    y = (y - y.min()) / (y.max() - y.min() + 1e-12)        # threshold = 1

    ax = viz.stage("2b_denoised_trend", 2, 1)
    viz.line(ax[0], x, "Normalized input trend x", color="C0", lw=0.8)
    viz.line(ax[1], y, "R-DAE denoised degradation trend y (threshold=1)",
             color="C1", lw=1.0)
    viz.draw(); viz.save()

    np.save(Path(viz.out) / "trend.npy", y)
    print(f"  denoised trend saved; range [{y.min():.4f}, {y.max():.4f}]")
    return rdae, y, (lo, hi)


# ------------------------------------------------------- stage 3a: improved FCM
def stage3_fcm(y, viz):
    """3a) Improved kernel FCM clustering of degradation features (live viz)."""
    print("\n=== STAGE 3A: improved FCM degradation-stage clustering ===")
    C = 3
    W, U, hard, hist = kernel_fcm(y, C=C, eps=0.3, lam=1e-4, iters=150)

    ax = viz.stage("3a_improved_fcm", 3, 1, figsize=(10, 9))
    viz.scatter(ax[0], np.arange(len(y)), y, c=hard,
                title=f"Hard cluster labels (C={C})")
    viz.line(ax[1], hist, "Objective J per iteration", color="C1")
    ax[1].set_xlabel("iteration")
    # membership matrix heatmap
    viz.heat(ax[2], W, "Membership W (clusters x time)")
    viz.draw(); viz.save()

    print(f"  centres: {U}; hard labels: {np.bincount(hard, minlength=C)}")
    return W, U, hard, hist


# ------------------------------------------------------- stage 3b: ordered stages
def stage3b_stages(y, hard, viz):
    """3b) Ordered degradation-stage boundaries (healthy / initial / rapid)."""
    print("\n=== STAGE 3B: ordered degradation-stage boundaries ===")
    t1, t2 = ordered_stages(y)
    N = len(y)
    ax = viz.stage("3b_ordered_stages", 1, 1, figsize=(10, 4))[0]
    cols = ["C0", "C1", "C3"]
    names = ["healthy", "initial degradation", "rapid degradation"]
    for (a, b, nm, c) in [(0, t1, names[0], cols[0]),
                          (t1, t2, names[1], cols[1]),
                          (t2, N, names[2], cols[2])]:
        ax.plot(np.arange(a, b), y[a:b], color=c, lw=1.2, label=nm)
    ax.axvline(t1, color="k", ls=":", lw=1)
    ax.axvline(t2, color="k", ls=":", lw=1)
    ax.set_title(f"Ordered stages: t1={t1}, t2={t2}")
    ax.set_xlabel("snapshot index"); ax.set_ylabel("degradation feature")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    viz.draw(); viz.save()
    print(f"  stage boundaries: healthy[0:{t1}], initial[{t1}:{t2}], rapid[{t2}:{N}]")
    return t1, t2


# ------------------------------------------------------------- stage 4: RUL
def stage4_rul(rdae, y, t1, t2, viz, epochs=30, batch_size=56):
    """4) RUL prediction via frozen encoder + FC head, sliding window (live)."""
    print("\n=== STAGE 4: RUL prediction (sliding-window, threshold=1) ===")
    N = len(y)
    forecaster = Forecaster(rdae)
    # train head on all windows before the rapid stage (normal degradation only)
    X_all = sliding_windows(y, WIN + 1)                      # (M, WIN+1, 1)
    X_in, T_in = X_all[:, :WIN, 0], X_all[:, WIN, 0]
    cut = max(t2, WIN + 2)                  # train on healthy + initial stage
    X_tr, T_tr = X_in[:cut], T_in[:cut]
    print(f"  forecaster train windows: {len(X_tr)} (up to snapshot {cut})")
    forecaster.fit(X_tr, T_tr, epochs=epochs, batch_size=batch_size, verbose=1)

    strategies = {
        "normal": t1,                        # last 20 points of health stage
        "gradual": (t1 + t2) // 2,           # mid initial stage
        "rapid": min(t2 + 10, N - WIN - 2),  # just into rapid stage
    }
    results = []
    for name, start in strategies.items():
        if start <= WIN or start >= N - 1:
            continue
        res = _recursive_forecast(forecaster, y, start, name, viz, epochs)
        results.append(res)
        print(f"  {name}: start={start}, actual_RUL={res['actual_RUL']}, "
              f"predicted_RUL={res['predicted_RUL']}")

    ax = viz.stage("4b_rul_summary", 1, 1, figsize=(10, 5))[0]
    viz.line(ax, y, "Degradation trend y (threshold=1 at top)", color="C0", lw=1.0)
    for res in results:
        s, pr = res["start"], res["predicted_RUL"]
        if pr is None:
            continue
        pred = np.full(pr, np.nan)
        ax.plot(np.arange(s, s + pr), np.linspace(y[s], 1.0, pr),
                color="C2", ls="--", lw=1.2, alpha=0.7)
    ax.axhline(1.0, color="k", ls=":", lw=1, label="failure threshold=1")
    ax.axvline(t1, color="C3", ls=":"); ax.axvline(t2, color="C3", ls=":")
    ax.set_title("RUL predictions under 3 strategies")
    ax.set_xlabel("snapshot"); ax.set_ylabel("degradation feature")
    ax.legend(fontsize=7); ax.grid(alpha=0.25)
    viz.draw(); viz.save()

    return results


def _recursive_forecast(forecaster, y, start, name, viz, epochs):
    """Recursive sliding-window prediction until threshold=1 (paper step c)."""
    N = len(y)
    max_iters = min(4 * N, 1500)          # safety cap for long RUL horizons
    win = list(y[start - WIN:start])
    pred = []
    step_fig = viz.stage(f"4a_rul_{name}", 2, 1, figsize=(9, 6))
    hist = []
    it = 0
    while it < max_iters:
        p = forecaster.predict_one(np.asarray(win, dtype=np.float32))
        pred.append(p)
        win = win[1:] + [p]
        it += 1
        if len(pred) % 50 == 0 or p >= 1.0 or it == max_iters:
            viz.line(step_fig[0], y, f"{name}: step {len(pred)}, p={p:.3f}",
                     color="C0", lw=0.8)
            step_fig[0].plot(np.arange(start, start + len(pred)), pred,
                             color="C2", lw=1.4, label="predicted")
            step_fig[0].axhline(1.0, color="k", ls=":", lw=1)
            step_fig[0].axvline(start, color="C3", ls="--", label="start")
            step_fig[0].legend(fontsize=7); step_fig[0].grid(alpha=0.25)
            viz.draw()
        if p >= 1.0:
            break
    viz.save()
    actual = N - start
    predicted = len(pred) if pred and pred[-1] >= 1.0 else None
    return {"strategy": name, "start": int(start),
            "actual_RUL": int(actual), "predicted_RUL": int(predicted)
            if predicted is not None else None,
            "pred_values": [float(v) for v in pred]}


# ------------------------------------------------------------------- metrics
def mae_rmse_mape(actual, predicted):
    if predicted is None:
        return {"MAE": None, "RMSE": None, "MAPE": None}
    a = np.array([actual], dtype=float); p = np.array([predicted], dtype=float)
    mae = float(np.mean(np.abs(p - a)))
    rmse = float(np.sqrt(np.mean((p - a) ** 2)))
    mape = float(100 * np.mean(np.abs((p - a) / np.maximum(np.abs(a), 1e-2))))
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape}


# ---------------------------------------------------------------------- main
def run(dataset, root, bearing, feature="rms", snr_db=None,
        epochs_rdae=40, epochs_fc=30, batch_size=56, out_dir=None,
        cache_dir=None, hp=None):
    out_dir = Path(out_dir or f"results/{dataset}_{bearing}_{feature}"
                       f"_snr{snr_db}")
    viz = Viz(out_dir)
    cache_dir = Path(cache_dir or out_dir)

    trend = stage1_feature(dataset, root, bearing, feature, snr_db, viz,
                           cache_dir)
    rdae, y, scale = stage2_rdae(trend, viz, epochs=epochs_rdae,
                                 batch_size=batch_size, hp=hp)
    W, U, hard, hist = stage3_fcm(y, viz)
    t1, t2 = stage3b_stages(y, hard, viz)
    results = stage4_rul(rdae, y, t1, t2, viz, epochs=epochs_fc,
                         batch_size=batch_size)

    # save results json
    out = {
        "dataset": dataset, "bearing": bearing, "feature": feature,
        "snr_db": snr_db, "scale": [float(scale[0]), float(scale[1])],
        "stage_boundaries": {"t1": int(t1), "t2": int(t2),
                             "N": int(len(y))},
        "fcm_centres": [float(v) for v in U],
        "rul_results": results,
        "metrics": {r["strategy"]: mae_rmse_mape(r["actual_RUL"],
                                                 r["predicted_RUL"])
                    for r in results},
    }
    (Path(out_dir) / "results.json").write_text(json.dumps(out, indent=2))
    print(f"\nAll results saved to {out_dir}")
    viz.close()
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Reproduce Shang et al. 2025 R-DAE+FCM RUL")
    p.add_argument("--dataset", choices=["ims", "xjtu"], required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--bearing", required=True)
    p.add_argument("--feature", default="rms", choices=["rms", "peak", "p2p", "kurtosis"])
    p.add_argument("--snr", type=float, default=None,
                   help="white-noise SNR in dB (e.g. 0 or -6) for robustness test")
    p.add_argument("--epochs-rdae", type=int, default=40)
    p.add_argument("--epochs-fc", type=int, default=30)
    p.add_argument("--batch", type=int, default=56)
    p.add_argument("--out", default=None)
    p.add_argument("--cache", default=None)
    a = p.parse_args()
    run(a.dataset, a.root, a.bearing, a.feature, a.snr,
        epochs_rdae=a.epochs_rdae, epochs_fc=a.epochs_fc, batch_size=a.batch,
        out_dir=a.out, cache_dir=a.cache)
