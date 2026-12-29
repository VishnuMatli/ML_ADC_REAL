from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn

PLOT_DIR = Path("plots")
PLOT_DIR.mkdir(exist_ok=True)


def save_plot(filename, figure=None):
    if figure is None:
        figure = plt.gcf()
    figure.savefig(PLOT_DIR / filename, dpi=300, bbox_inches="tight")


# Set the path to the dataset
#Folder = Path("Bearing DataSet/XJTU-SY Data set/Dataset/XJTU-SY_Bearing_Datasets/35Hz12kN/Bearing1_3")
#Folder = Path("Bearing DataSet/XJTU-SY Data set/Dataset/XJTU-SY_Bearing_Datasets/37.5Hz11kN/Bearing2_3")
Folder = Path("Bearing DataSet/XJTU-SY Data set/Dataset/XJTU-SY_Bearing_Datasets/40Hz10kN/Bearing3_2")

#files are in csv format, so we sort them as numbers
files = sorted(Folder.glob("*.csv"), key=lambda f: int(f.stem))

# Function to read the vibration signal from a CSV file
def read_signal(path):
    return np.loadtxt(path, delimiter=',', skiprows=1, usecols=0)

first = read_signal(files[0]) # Read the first file
last = read_signal(files[-1]) # Read the last file
print("Samples per file: ",len(first))

# Function to compute the root mean square (RMS) of a signal
def rms(x):
    x=x-x.mean() #removing sensor offset
    return np.sqrt(np.mean(x**2)) # average vibration strength

values = []
plt.figure()

# Loop through each CSV file, compute the RMS, and plot the trend
for i, f in enumerate(files):
    values.append(rms(read_signal(f)))
    # Update the plot every 5 files or at the last file
    if i % 5 == 0 or i == len(files) - 1 :
        plt.cla()
        plt.plot(values)
        plt.title(f"Vibration RMS Trend - File {i+1}/{len(files)}")
        plt.xlabel("Measurement Number (CSV File Index)")
        plt.ylabel("Vibration RMS Amplitude")
        plt.grid(True, alpha=0.3)
        plt.pause(0.01)

# Convert the list of RMS values to a NumPy array for further processing
values = np.array(values)
print("First: ",values[0]," Max:",values.max())
save_plot("rms_trend.png")
plt.show()

#Scale to range 0..1
x = (values - values.min()) / (values.max() - values.min())

#Cut into overlapping windows of 20 points
WIN=20
windows=np.array([x[i:i+WIN] for i in range(len(x)-WIN+1)])

print("Scaled range: ",x.min(),x.max())
print("Windows shape: ",windows.shape)

# Plot example windows to visualize the degradation process
plt.figure()
for i in [0,80,len(windows)-1]:
    plt.plot(windows[i],label=f"Window {i}")
plt.xlabel("Time Step Within Window")
plt.ylabel("Normalized RMS Amplitude (0–1)")
plt.title("Bearing Degradation: Healthy to Failure")
plt.legend()
plt.grid(True, alpha=0.3)
save_plot("degradation_windows.png")
plt.show()

# Set the random seed for reproducibility
torch.manual_seed(0)

#shape: number of windows, time steps, features per step
X=torch.tensor(windows, dtype=torch.float32).unsqueeze(-1)
print("Input: ",X.shape)

# Define two LSTM layers to process the input windows
lstm1=nn.LSTM(input_size=1, hidden_size=400, batch_first=True)
lstm2=nn.LSTM(input_size=400, hidden_size=200, batch_first=True)

# Pass the input through the LSTM layers and print the shapes of the hidden states
h1, _ = lstm1(X)
h2, _ = lstm2(h1)
print("After LSTM 1: ",h1.shape)
print("After LSTM 2: ",h2.shape)

# Visualize the hidden state activations of the first LSTM layer for a specific window
plt.figure()
plt.imshow(h1[80].detach().numpy()[:,:40].T, aspect="auto")
plt.title("LSTM Encoder: Hidden State Activation")
plt.xlabel("Time Step Within Sequence")
plt.ylabel("LSTM Hidden Neuron Index")
plt.colorbar(label="Hidden State Activation Value")
plt.colorbar()
save_plot("lstm_hidden_activations.png")
plt.show()

# Define the RDAE model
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

        #Dropout layers to prevent overfitting
        self.drop_enc=nn.Dropout(0.52)
        self.drop_dec=nn.Dropout(0.23)

    # Define the forward pass of the RDAE model
    def forward(self,x):
        h, _ = self.enc1(x)
        h, _ = self.enc2(self.drop_enc(h))
        z = torch.relu(self.latent(h))
        h, _ = self.dec1(z)
        h, _ = self.dec2(self.drop_dec(h))
        return torch.sigmoid(self.out(h))

# Function to add noise to the input signal for training the denoising autoencoder
def add_noise(x):
    return (x + 0.05 * torch.randn_like(x)).clamp(0,1)

# Instantiate the RDAE model, add noise to the input windows, and pass them through the model
model = RDAE()
noisy = add_noise(X)
output = model(noisy)
print("Output: ",output.shape)

plt.figure()
plt.plot(X[80].numpy(), label="Clean")
plt.plot(noisy[80].numpy(),"x", label="Noisy input")
plt.plot(output[80].detach().numpy(), label="Output (untrained)")
plt.title("RDAE Signal Reconstruction")
plt.xlabel("Time Step Within Window")
plt.ylabel("Normalized RMS Amplitude (0–1)")
plt.legend()
plt.grid(True, alpha=0.3)
save_plot("rdae_reconstruction.png")
plt.show()

# Set up the optimizer and loss function for training the RDAE model
'''optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.BCELoss()
losses = []

# Set up the training loop for the RDAE model
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 7))

# Train the RDAE model for 150 epochs
for epoch in range(150):
    model.train()
    order = torch.randperm(len(X)) # Randomly shuffle the order of the training windows
    total=0
    # Loop through the shuffled windows in batches of 56 for training
    for idx in order.split(56):
        clean = X[idx] # Get the clean windows for the current batch
        output = model(add_noise(clean)) # Pass the noisy windows through the model to get the output
        loss = loss_fn(output, clean) # Compute the binary cross-entropy loss between the output and the clean windows
        optimizer.zero_grad() # Zero the gradients of the optimizer
        loss.backward() # Backpropagate the loss to compute gradients
        optimizer.step() # Update the model parameters using the optimizer
        total += loss.item() * len(idx) # Accumulate the total loss for the current batch
    losses.append(total / len(X)) # Store the average loss for the current epoch

    if epoch % 5 == 0 or epoch == 149: # Visualize the training progress every 5 epochs and at the last epoch
        model.eval() # Set the model to evaluation mode for testing
        with torch.no_grad(): # Disable gradient computation for testing
            test = model(noisy[80:81]) # Pass a specific noisy window through the model to get the reconstructed output
        ax1.clear() # Clear the first subplot for plotting the training loss
        ax1.plot(losses) # Plot the training loss over epochs

        ax1.set_title(f"RDAE Training Loss - Epoch {epoch+1}")
        ax1.set_xlabel("Training Epoch")
        ax1.set_ylabel("Binary Cross Entropy Loss")
        ax1.grid(True, alpha=0.3)

        ax2.clear()
        ax2.plot(X[80].numpy(), label="Original Clean Signal")
        ax2.plot(noisy[80].numpy(), "x", label="Noisy Input")
        ax2.plot(test[0].numpy(), label="Reconstructed Signal")

        ax2.set_title("RDAE Denoising Performance")
        ax2.set_xlabel("Time Step Within Window")
        ax2.set_ylabel("Normalized RMS Amplitude (0–1)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        save_plot(f"training_epoch_{epoch + 1:03}.png", fig)
        plt.pause(0.01)
        print(epoch + 1, losses[-1])

torch.save(model.state_dict(), "rdae1.pt")
'''
plt.show()

model.load_state_dict(torch.load("rdae3.pt"))

model.eval() #Set the model to evaluation mode for testing
with torch.no_grad():
    rebuilt=model(X).squeeze(-1).numpy() # Reconstruct the clean signals from the noisy inputs

trend=np.concatenate([rebuilt[0],rebuilt[1:,-1]]) # Concatenate the first window and the last element of each subsequent window
print("Trend length: ",len(trend)) 
print("Mean absolute error: ",np.abs(trend - x).mean())

hi=(trend - trend.min()) / (trend.max() - trend.min()) # Normalize the reconstructed trend to the range [0, 1]
np.save("hi.npy",hi)

plt.figure()
plt.plot(x, label="Normalized RMS Vibration")
plt.plot(hi, label="RDAE Health Indicator")

plt.title("Bearing Health Indicator Evolution")
plt.xlabel("Measurement Number (CSV File Index)")
plt.ylabel("Normalized Health Indicator (0–1)")
plt.legend()
plt.grid(True, alpha=0.3)
save_plot("bearing_health_indicator.png")
plt.show()

#FCM
C, m, eps = 3, 2.0, 0.3 # Number of clusters, fuzziness parameter, and kernel width
y = hi # Use the normalized health indicator as input for FCM clustering
centers = np.array([0.0, 0.5, 1.0]) # Initialize cluster centers for FCM clustering
for it in range(100): # Perform FCM clustering for a maximum of 100 iterations
    #Gaussian kernel: 1=same as center, 0=far away
    K = np.exp(-(y[None,:] - centers[:, None])**2 / eps**2) # Compute the Gaussian kernel matrix based on the distance between data points and cluster centers
    d = 1 - K + 1e-9 # Compute the distance matrix for FCM clustering

    U = d ** (-1 / (m - 1)) # Compute the membership matrix for FCM clustering based on the distance matrix and fuzziness parameter
    U = U / U.sum(axis=0) # Normalize the membership matrix to ensure that the sum of memberships for each data point is equal to 1

    new = (U**m * K * y).sum(axis=1) / (U**m * K).sum(axis=1) # Update the cluster centers based on the membership matrix and the input data
    shift = np.abs(new - centers).max() # Compute the maximum shift in cluster centers to check for convergence
    centers = new # Update the cluster centers for the next iteration
    labels = U.argmax(axis=0) # Assign each data point to the cluster with the highest membership value

    plt.clf()

    plt.subplot(2, 1, 1)
    plt.scatter(range(len(y)), y, c=labels, s=10)

    plt.title(f"Bearing Degradation Stages - FCM Iteration {it+1}")
    plt.xlabel("Measurement Number (CSV File Index)")
    plt.ylabel("Health Indicator (0–1)")
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 1, 2)
    plt.plot(U.T)

    plt.title("FCM Cluster Membership Probabilities")
    plt.xlabel("Measurement Number (CSV File Index)")
    plt.ylabel("Membership Probability (0–1)")
    plt.legend(["Healthy", "Initial Degradation", "Rapid Degradation"])
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.pause(0.3)

    if shift < 1e-5: # Convergence criterion: if the maximum shift in cluster centers is less than 1e-5, stop the iterations
        break

print("Centers: ",centers) # Print the final cluster centers
for k in range(C): # Loop through each cluster to identify the time intervals corresponding to each degradation stage
    t=np.where(labels == k)[0] # Find the indices of data points belonging to the current cluster
    print("Cluster ", k, " from minute ", t.min(), " to ", t.max()) # Print the time interval (in minutes) corresponding to the current degradation stage

save_plot("fcm_degradation_stages.png")
plt.show()

def cost(segment):
    #low when the points in a block behave alike
    return len(segment) * np.log(segment.var() + 1e-5)

N=len(hi) # Number of data points
best=np.inf # Initialize the best cost to infinity

# try every possible pair of cut points
for a in range(22, N-9):        #healthy: at least 22 points
    for b in range(a+5, N-4):   #other stages: at least 5 points
        total = cost(hi[:a]) + cost(hi[a:b]) + cost(hi[b:]) # Compute the total cost for the current segmentation defined by cut points a and b
        if total < best: # Update the best cost and the corresponding cut points if the current total cost is lower than the best cost found so far
            best, t1, t2 = total, a, b # Store the best cost and the corresponding cut points for the initial and rapid degradation stages

print("Initial degradation starts at minute ",t1)
print("Rapid degradation starts at minute ",t2)

plt.figure(figsize=(12, 5))

plt.plot(range(0, t1), hi[:t1], label="Healthy Stage")
plt.plot(range(t1, t2), hi[t1:t2], label="Initial Degradation Stage")
plt.plot(range(t2, N), hi[t2:], label="Rapid Degradation Stage")

plt.axvline(t1, linestyle="--", color="gray",
            label="Initial Degradation Onset")

plt.axvline(t2, linestyle="--", color="black",
            label="Rapid Degradation Onset")

plt.title("Bearing Degradation Stage Identification")
plt.xlabel("Measurement Number (CSV File Index)")
plt.ylabel("Normalized Bearing Health Indicator (0–1)")

plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
save_plot("degradation_stage_identification.png")
plt.show()