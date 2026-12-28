from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn

Folder = Path("Bearing DataSet/XJTU-SY Data set/Dataset/XJTU-SY_Bearing_Datasets/35Hz12kN/Bearing1_3")
#Folder = Path("Bearing DataSet/XJTU-SY Data set/Dataset/XJTU-SY_Bearing_Datasets/37.5Hz11kN/Bearing2_3")
#Folder = Path("Bearing DataSet/XJTU-SY Data set/Dataset/XJTU-SY_Bearing_Datasets/40Hz10kN/Bearing3_2")

#files are in csv format, so we sort them as numbers
files = sorted(Folder.glob("*.csv"), key=lambda f: int(f.stem))

def read_signal(path):
    return np.loadtxt(path, delimiter=',', skiprows=1, usecols=0)

first = read_signal(files[0])
last = read_signal(files[-1])
print("Samples per file: ",len(first))

def rms(x):
    x=x-x.mean() #removing sensor offset
    return np.sqrt(np.mean(x**2)) # average vibration strength

values = []
plt.figure()

for i, f in enumerate(files):
    values.append(rms(read_signal(f)))

    if i % 5 == 0 or i == len(files) - 1 :
        plt.cla()
        plt.plot(values)
        plt.title(f"RMS Trend: file {i+1}/{len(files)}")
        plt.xlabel("Time (min)")
        plt.ylabel("RMS")
        plt.pause(0.01)

values = np.array(values)
print("First: ",values[0]," Max:",values.max())
plt.show()

#Scale to range 0..1
x = (values - values.min()) / (values.max() - values.min())

#Cut into overlapping windows of 20 points
WIN=20
windows=np.array([x[i:i+WIN] for i in range(len(x)-WIN+1)])

print("Scaled range: ",x.min(),x.max())
print("Windows shape: ",windows.shape)

plt.figure()
for i in [0,80,len(windows)-1]:
    plt.plot(windows[i],label=f"Window {i}")
plt.legend()
plt.title("Healthy, degrading and failing windows")
plt.show()

torch.manual_seed(0)

#shape: number of windows, time steps, features per step
X=torch.tensor(windows, dtype=torch.float32).unsqueeze(-1)
print("Input: ",X.shape)

lstm1=nn.LSTM(input_size=1, hidden_size=400, batch_first=True)
lstm2=nn.LSTM(input_size=400, hidden_size=200, batch_first=True)

h1, _ = lstm1(X)
h2, _ = lstm2(h1)
print("After LSTM 1: ",h1.shape)
print("After LSTM 2: ",h2.shape)

plt.figure()
plt.imshow(h1[80].detach().numpy()[:,:40].T, aspect="auto")
plt.title("LSTM 1: First 40 units over 20 time steps (untrained)")
plt.xlabel("Time step")
plt.ylabel("Unit")
plt.colorbar()
plt.show()

class RDAE(nn.Module):
    def __init__(self):
        super().__init__()
        #Encoder: compress
        self.enc1=nn.LSTM(1,400,batch_first=True)
        self.enc2=nn.LSTM(400,200,batch_first=True)
        self.latent=nn.Linear(200,100)

        #Decoder: rebuild
        self.dec1=nn.LSTM(100,200,batch_first=True)
        self.dec2=nn.LSTM(200,400,batch_first=True)
        self.out=nn.Linear(400,1)

        #dropout values from Table 2
        self.drop_enc=nn.Dropout(0.52)
        self.drop_dec=nn.Dropout(0.23)

    def forward(self,x):
        h, _ = self.enc1(x)
        h, _ = self.enc2(self.drop_enc(h))
        z = torch.relu(self.latent(h))
        h, _ = self.dec1(z)
        h, _ = self.dec2(self.drop_dec(h))
        return torch.sigmoid(self.out(h))

def add_noise(x):
    return (x + 0.05 * torch.randn_like(x)).clamp(0,1)

model = RDAE()
noisy = add_noise(X)
output = model(noisy)
print("Output: ",output.shape)

plt.figure()
plt.plot(X[80].numpy(), label="Clean")
plt.plot(noisy[80].numpy(),"x", label="Noisy input")
plt.plot(output[80].detach().numpy(), label="Output (untrained)")
plt.legend()
#plt.show()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.BCELoss()
losses = []

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7))

for epoch in range(150):
    model.train()
    order = torch.randperm(len(X))
    total=0
    for idx in order.split(56):
        clean = X[idx]
        output = model(add_noise(clean))
        loss = loss_fn(output, clean)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(idx)
    losses.append(total / len(X))

    if epoch % 5 == 0 or epoch == 149:
        model.eval()
        with torch.no_grad():
            test = model(noisy[80:81])
        ax1.clear()
        ax1.plot(losses)
        ax1.set_title(f"Loss, epoch {epoch+1}: {losses[-1]:.4f}")
        ax2.clear()
        ax2.plot(X[80].numpy(), label="Clean")
        ax2.plot(noisy[80].numpy(),"x", label="Noisy input")
        ax2.plot(test[0].numpy(), label="Output")
        ax2.legend()
        plt.pause(0.01)
        print(epoch + 1, losses[-1])

torch.save(model.state_dict(), "rdae1.pt")
plt.show()

#model.load_state_dict(torch.load("rdae.pt"))

model.eval()
with torch.no_grad():
    rebuilt=model(X).squeeze(-1).numpy()

trend=np.concatenate([rebuilt[0],rebuilt[1:,-1]])
print("Trend length: ",len(trend))
print("Mean absolute error: ",np.abs(trend - x).mean())

hi=(trend - trend.min()) / (trend.max() - trend.min())
np.save("hi.npy",hi)

plt.figure()
plt.plot(x, label="Scaled RMS")
plt.plot(hi, label="R-DAE health indicator")
plt.xlabel("Time (min)")
plt.legend()
plt.show()

#FCM
C, m, eps = 3, 2.0, 0.3
y = hi
centers = np.array([0.0, 0.5, 1.0])
for it in range(100):
    #Gaussian kernel: 1=same as center, 0=far away
    K = np.exp(-(y[None,:] - centers[:, None])**2 / eps**2)
    d = 1 - K + 1e-9

    U = d ** (-1 / (m - 1))
    U = U / U.sum(axis=0)

    new = (U**m * K * y).sum(axis=1) / (U**m * K).sum(axis=1)
    shift = np.abs(new - centers).max()
    centers = new
    labels = U.argmax(axis=0)

    plt.clf()
    plt.subplot(2,1,1)
    plt.scatter(range(len(y)),y,c=labels,s=10)
    plt.title(f"Clusters, iteration {it+1}")
    plt.subplot(2,1,2)
    plt.plot(U.T)
    plt.title("Membership of each point")
    plt.pause(0.3)

    if shift < 1e-5:
        break

print("Centers: ",centers)
for k in range(C):
    t=np.where(labels == k)[0]
    print("Cluster ", k, " from minute ", t.min(), " to ", t.max())

plt.show()

def cost(segment):
    #low when the points in a block behave alike
    return len(segment) * np.log(segment.var() + 1e-5)

N=len(hi)
best=np.inf

# try every possible pair of cut points
for a in range(22, N-9):        #healthy: at least 22 points
    for b in range(a+5, N-4):   #other stages: at least 5 points
        total = cost(hi[:a]) + cost(hi[a:b]) + cost(hi[b:])
        if total < best:
            best, t1, t2 = total, a, b

print("Initial degradation starts at minute ",t1)
print("Rapid degradation starts at minute ",t2)

plt.figure()
plt.plot(range(0,t1), hi[:t1],label="Healthy")
plt.plot(range(t1,t2), hi[t1:t2], label="Initial")
plt.plot(range(t2, N), hi[t2:], label="Rapid")
plt.axvline(t1, ls="--", c="gray")
plt.axvline(t2, ls="--", c="gray")
plt.legend()
plt.show()
'''
#predict
def encode(w):
    model.eval()
    with torch.no_grad():
        h, _ = model.enc1(w)
        h, _ = model.enc2(h)
        return torch.relu(model.latent(h))[:, -1]

series = torch.tensor(hi, dtype=torch.float32)

def predict_rul(start, name):
    #train only on data BEFORE start point
    W = torch.stack([series[i:i+21] for i in range(start - 20)])
    features=encode(W[:, :20].unsqueeze(-1))
    target = (W[:, 20:] - W[:, 19:20]) * 100
    head = nn.Sequential(nn.Linear(100,400), nn.ReLU(), nn.Dropout(0.2), nn.Linear(400,400), nn.ReLU(), nn.Linear(400,1))
    opt = torch.optim.Adam(head.parameters(), lr=0.001)
    for epoch in range(300):
        loss = nn.functional.mse_loss(head(features), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    head.eval()

    window = series[start-20:start].clone()
    pred = []
    plt.figure()
    while len(pred) < 500:
        with torch.no_grad():
            p = window[-1].item() + head(encode(window.view(1,20,1))).item() / 100
        pred.append(p)
        window = torch.cat([window[1:], torch.tensor([p])])
        if len(pred) % 5 == 0 or p >= 1:
            plt.cla()
            plt.plot(hi, label="actual")
            plt.plot(range(start, start + len(pred)), pred, label="predicted")
            plt.axhline(1, ls=":", c="k")
            plt.title(f"{name}: step {len(pred)}")
            plt.legend()
            plt.pause(0.01)
        if p >= 1:
            break

    result = len(pred) if pred[-1] >= 1 else "not reached"
    print(name, "| start:", start, "| actual RUL:", N - start, "| predicted:", result)
    return result                      # last line INSIDE the function


# ---- from here on: no indentation, outside the function ----

predict_rul(t1, "Normal")
predict_rul((t1 + t2) // 2, "Gradual")
predict_rul(t2 + 1, "Rapid")
plt.show()                             # close the 3 windows to continue

fail = int(np.argmax(hi))
print("Indicator reaches 1 at minute", fail)
for s in [(t1 + t2) // 2, t2 + 1]:
    print("start", s, "| to end of life:", N - s, "| to threshold:", fail - s + 1)

def split(h):
    best = np.inf
    for a in range(22, len(h) - 9):
        for b in range(a + 5, len(h) - 4):
            total = cost(h[:a]) + cost(h[a:b]) + cost(h[b:])
            if total < best:
                best, s1, s2 = total, a, b
    return s1, s2

print("Split on raw RMS:", split(x))

for start in [302, 358, 442]:          # paper's start points
    results = []
    for seed in range(5):
        torch.manual_seed(seed)
        results.append(predict_rul(start, f"seed {seed}"))
        plt.close("all")
    print("start", start, "| true:", fail - start + 1, "| predictions:", results)'''