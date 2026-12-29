"""Bearing RUL (after Shang et al., Measurement 256, 2025), XJTU-SY data."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn

# ============ 1. SETTINGS ============
ROOT = Path("Bearing DataSet/XJTU-SY Data set/Dataset/XJTU-SY_Bearing_Datasets")
BEARING = "2_3"                 # "1_3", "2_3" or "3_2"
FOLDERS = {"1_3": "35Hz12kN/Bearing1_3", "2_3": "37.5Hz11kN/Bearing2_3",
           "3_2": "40Hz10kN/Bearing3_2"}
STARTS = {"1_3": [59, 103, 147], "2_3": [302, 358, 442],      # paper, Table 6
          "3_2": [1275, 1753, 2213]}
DECODER = "lstm"                # "lstm" (Fig. 2) or "dense" (another reading of Table 2)
FORECAST = "delta"              # "delta" (our change) or "value" (as the paper describes)
WIN, EPOCHS, BATCH, NOISE = 20, 150, 56, 0.05
SEEDS, MAX_STEPS = 5, 2000
OUT = Path(f"results/{BEARING}_{DECODER}_{FORECAST}")


# ============ 2. DATA ============
def load_rms():
    files = sorted((ROOT / FOLDERS[BEARING]).glob("*.csv"), key=lambda f: int(f.stem))
    if not files:
        raise SystemExit("No CSV files found. Check ROOT.")
    values = []
    for i, f in enumerate(files):
        sig = np.loadtxt(f, delimiter=",", skiprows=1, usecols=0)   # horizontal
        if i == 0:
            plt.figure("0 Raw vibration", figsize=(10, 3))
            plt.plot(sig, lw=0.7)
            plt.title(f"Raw vibration input: {f.name}")
            plt.xlabel("Sample")
            plt.ylabel("Amplitude")
            plt.tight_layout()
            plt.savefig(OUT / "0_raw_vibration.png", dpi=150)
        values.append(sig.std())                                    # RMS without offset
        if i % 10 == 0 or i == len(files) - 1:
            plt.figure("1 RMS"); plt.clf(); plt.plot(values)
            plt.title(f"RMS, file {i+1}/{len(files)}")
            plt.xlabel("Snapshot")
            plt.ylabel("RMS")
            plt.tight_layout()
            if i == len(files) - 1:
                plt.savefig(OUT / "1_rms_trend.png", dpi=150)
            plt.pause(0.01)
    return np.array(values)


def scale(v):
    return (v - v.min()) / (v.max() - v.min())


# ============ 3. R-DAE ============
class RDAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.LSTM(1, 400, batch_first=True)
        self.enc2 = nn.LSTM(400, 200, batch_first=True)
        self.latent = nn.Linear(200, 100)
        self.drop_enc, self.drop_dec = nn.Dropout(0.52), nn.Dropout(0.23)
        if DECODER == "lstm":
            self.dec1 = nn.LSTM(100, 200, batch_first=True)
            self.dec2 = nn.LSTM(200, 400, batch_first=True)
        else:
            self.dec1 = nn.Linear(100, 400)
            self.dec2 = nn.Linear(400, 400)
        self.out = nn.Linear(400, 1)

    def encode(self, x):
        h, _ = self.enc1(x)
        h, _ = self.enc2(self.drop_enc(h))
        return torch.relu(self.latent(h))

    def forward(self, x):
        z = self.encode(x)
        if DECODER == "lstm":
            h, _ = self.dec1(z)
            h, _ = self.dec2(self.drop_dec(h))
        else:
            h = torch.relu(self.dec2(self.drop_dec(torch.relu(self.dec1(z)))))
        return torch.sigmoid(self.out(h))       # 0..1, needed for BCE (Eq. 11)


def train_rdae(X):
    torch.manual_seed(0)
    model = RDAE()
    path = OUT / "rdae.pt"
    if path.exists():                           # delete the file to retrain
        model.load_state_dict(torch.load(path))
        return model.eval()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    losses, probe = [], X[[len(X) // 2]]
    for epoch in range(EPOCHS):
        model.train()
        total = 0
        for idx in torch.randperm(len(X)).split(BATCH):
            noisy = (X[idx] + NOISE * torch.randn_like(X[idx])).clamp(0, 1)
            loss = nn.functional.binary_cross_entropy(model(noisy), X[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(idx)
        losses.append(total / len(X))
        if epoch % 5 == 0 or epoch == EPOCHS - 1:
            model.eval()
            with torch.no_grad():
                out, z = model(probe), model.encode(probe)
            plt.figure("2 Training", figsize=(8, 8)); plt.clf()
            plt.subplot(3, 1, 1); plt.plot(losses); plt.title(f"Loss, epoch {epoch+1}")
            plt.subplot(3, 1, 2); plt.plot(probe[0], label="clean")
            plt.plot(out[0], label="rebuilt"); plt.legend()
            plt.subplot(3, 1, 3); plt.imshow(z[0].T, aspect="auto"); plt.title("Latent features")
            plt.tight_layout(); plt.pause(0.01)
            print(f"epoch {epoch+1}: loss {losses[-1]:.4f}")
    plt.savefig(OUT / "2_training.png")
    torch.save(model.state_dict(), path)
    return model.eval()


def health_indicator(model, X):
    with torch.no_grad():
        r = model(X).squeeze(-1).numpy()
    return scale(np.concatenate([r[0], r[1:, -1]]))


# ============ 4. STAGES ============
def fcm(y, lam=1e-4, eps=0.3, m=2.0):
    """Gaussian-kernel FCM with the n*log(n) term of Eq. 15 (lambda is our choice)."""
    centers, U = np.array([0.0, 0.5, 1.0]), None
    for it in range(100):
        K = np.exp(-(y[None] - centers[:, None]) ** 2 / eps ** 2)
        d = 1 - K + 1e-9
        if U is None:
            U = d ** (-1 / (m - 1)); U /= U.sum(0)
        n = (U ** m).sum(1)
        d = np.maximum(d + lam * (np.log(n) + 1)[:, None], 1e-9)
        U = d ** (-1 / (m - 1)); U /= U.sum(0)
        new = (U ** m * K * y).sum(1) / (U ** m * K).sum(1)
        done, centers = np.abs(new - centers).max() < 1e-5, new
        plt.figure("3 FCM"); plt.clf()
        plt.scatter(range(len(y)), y, c=U.argmax(0), s=8)
        plt.title(f"Iteration {it+1}"); plt.pause(0.05)
        if done:
            break
    plt.savefig(OUT / "3_fcm.png")


def time_split(y):
    """Our addition: the two cut points giving the most consistent time blocks."""
    N = len(y)
    s, q = np.r_[0, np.cumsum(y)], np.r_[0, np.cumsum(y ** 2)]

    def cost(a, b):
        var = np.maximum((q[b] - q[a]) / (b - a) - ((s[b] - s[a]) / (b - a)) ** 2, 0)
        return (b - a) * np.log(var + 1e-5)

    best = (np.inf, 0, 0)
    for a in range(22, N - 9):
        b = np.arange(a + 5, N - 4)
        total = cost(0, a) + cost(a, b) + cost(b, N)
        k = total.argmin()
        if total[k] < best[0]:
            best = (total[k], a, int(b[k]))
    return best[1], best[2]


# ============ 5. REMAINING USEFUL LIFE ============
def predict_rul(model, series, start, seed):
    torch.manual_seed(seed)
    W = series[:start].unfold(0, WIN + 1, 1)            # only data before start
    with torch.no_grad():
        features = model.encode(W[:, :WIN].unsqueeze(-1))[:, -1]
    target = W[:, WIN:]
    if FORECAST == "delta":
        target = (target - W[:, WIN-1:WIN]) * 100
    head = nn.Sequential(nn.Linear(100, 400), nn.ReLU(), nn.Dropout(0.2),
                         nn.Linear(400, 400), nn.ReLU(), nn.Linear(400, 1))
    opt = torch.optim.Adam(head.parameters(), lr=0.001)
    for _ in range(300):
        loss = nn.functional.mse_loss(head(features), target)
        opt.zero_grad(); loss.backward(); opt.step()
    head.eval()

    window, pred = series[start-WIN:start].clone(), []
    while len(pred) < MAX_STEPS:
        with torch.no_grad():
            p = head(model.encode(window.view(1, WIN, 1))[:, -1]).item()
        if FORECAST == "delta":
            p = window[-1].item() + p / 100
        pred.append(p)
        window = torch.cat([window[1:], torch.tensor([p])])
        if p >= 1:
            break
    plt.figure(f"4 RUL start {start}"); plt.clf()
    plt.plot(series, label="actual")
    plt.plot(range(start, start + len(pred)), pred, label="predicted")
    plt.axhline(1, ls=":", c="k"); plt.legend()
    plt.title(f"Start {start}, seed {seed}"); plt.pause(0.05)
    plt.savefig(OUT / f"4_rul_{start}_seed{seed}.png")
    return len(pred) if pred[-1] >= 1 else None


# ============ 6. MAIN ============
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x = scale(load_rms())
    X = torch.tensor(x, dtype=torch.float32).unfold(0, WIN, 1).unsqueeze(-1).clone()

    model = train_rdae(X)
    hi = health_indicator(model, X)
    fail = int(hi.argmax())
    print(f"files {len(x)} | rebuild error {np.abs(hi - x).mean():.4f} | threshold at {fail}")

    plt.figure("2b Health indicator", figsize=(10, 4))
    plt.plot(x, label="Normalized RMS", alpha=0.7)
    plt.plot(hi, label="R-DAE health indicator", lw=1.5)
    plt.xlabel("Snapshot")
    plt.ylabel("Normalized feature")
    plt.title("R-DAE degradation feature")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / "2b_health_indicator.png", dpi=150)

    fcm(hi)
    t1, t2 = time_split(hi)
    print(f"time split: initial {t1}, rapid {t2} | on raw RMS: {time_split(x)}")

    plt.figure("3b Degradation stages", figsize=(10, 4))
    plt.plot(np.arange(0, t1), hi[:t1], label="Healthy")
    plt.plot(np.arange(t1, t2), hi[t1:t2], label="Initial degradation")
    plt.plot(np.arange(t2, len(hi)), hi[t2:], label="Rapid degradation")
    plt.axvline(t1, color="black", ls="--", alpha=0.6)
    plt.axvline(t2, color="black", ls="--", alpha=0.6)
    plt.xlabel("Snapshot")
    plt.ylabel("Health indicator")
    plt.title(f"Degradation stages: t1={t1}, t2={t2}")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / "3b_degradation_stages.png", dpi=150)

    series = torch.tensor(hi, dtype=torch.float32)
    report = []
    for start in STARTS[BEARING]:
        runs = [predict_rul(model, series, start, s) for s in range(SEEDS)]
        reached = [r for r in runs if r is not None]
        median = np.median(reached) if reached else "none"
        report.append(f"start {start} | true to threshold {fail - start + 1 if fail >= start else 'already passed'} | "
                      f"to end of life {len(hi) - start} | runs {runs} | "
                      f"reached {len(reached)}/{SEEDS}, median of reached {median}")
        print(report[-1])
    (OUT / "results.txt").write_text("\n".join(report))
    plt.show()


if __name__ == "__main__":
    main()