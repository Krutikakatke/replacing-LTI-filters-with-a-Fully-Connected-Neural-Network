import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import firwin, lfilter
import torch
from nn_model import FIRNet
from sklearn.metrics import mean_squared_error

# -------------------------------
# 1. Generate Signal
# -------------------------------
fs = 16000
t = np.linspace(0, 1, fs)

signal = np.sin(2*np.pi*1000*t) + np.sin(2*np.pi*3000*t)

noise = np.random.normal(0, 0.5, len(signal))
noisy_signal = signal + noise

# -------------------------------
# 2. FIR Filter
# -------------------------------
num_taps = 32
cutoff = 5000

fir_coeff = firwin(num_taps, cutoff, fs=fs)
filtered_signal = lfilter(fir_coeff, 1.0, noisy_signal)

# -------------------------------
# 3. Create Dataset
# -------------------------------
window_size = 32

X = []
y = []

for i in range(window_size, len(noisy_signal)):
    X.append(noisy_signal[i-window_size:i])
    y.append(filtered_signal[i])

X = np.array(X)
y = np.array(y)

print("Input shape:", X.shape)
print("Target shape:", y.shape)

# Save original y for correct MSE later
y_original = y.copy()

# Normalize
X_mean = X.mean()
X_std = X.std()
y_mean = y.mean()
y_std = y.std()

X = (X - X_mean) / X_std
y = (y - y_mean) / y_std

# -------------------------------
# 4. Convert to Torch
# -------------------------------
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)



# -------------------------------
# 5. Initialize Model
# -------------------------------
model = FIRNet()

criterion = torch.nn.MSELoss()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 🔥 Learning rate scheduler
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

# -------------------------------
# 6. Training Loop
# -------------------------------
epochs = 100

for epoch in range(epochs):
    model.train()

    output = model(X_tensor)
    loss = criterion(output, y_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 🔥 Update learning rate
    scheduler.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.6f}")

# -------------------------------
# 7. Predict using NN
# -------------------------------
model.eval()
with torch.no_grad():
    y_pred = model(X_tensor).numpy().flatten()

# Denormalize prediction
y_pred = y_pred * y_std + y_mean

# -------------------------------
# 8. Compute MSE (CORRECT)
# -------------------------------
mse = mean_squared_error(y_original, y_pred)
print("Final MSE:", mse)

# -------------------------------
# 9. Compare FIR vs NN
# -------------------------------
plt.figure(figsize=(10,6))
plt.plot(y_original[:500], label="FIR Output")
plt.plot(y_pred[:500], label="NN Output")
plt.legend()
plt.title("FIR vs Neural Network")
plt.show()