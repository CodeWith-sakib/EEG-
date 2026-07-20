import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import firwin, freqz

# Specifications
ws1 = 0.30
wp1 = 0.40
ws2 = 0.60
wp2 = 0.80
As = 50

# Filter length using Hamming window formula
delta_f = min(wp1 - ws1, wp2 - ws2)
N = int(np.ceil(3.3 / delta_f))

if N % 2 == 0:
    N += 1

print("Filter Length =", N)

# Cutoff frequencies
fc1 = (ws1 + wp1) / 2
fc2 = (ws2 + wp2) / 2

print("Cutoff Frequencies =", fc1, fc2)

# Manual implementation
M = (N - 1) // 2
n = np.arange(N)
h = np.zeros(N)

for i in range(N):
    k = i - M

    if k == 0:
        h[i] = 2 * (fc2 - fc1)
    else:
        h[i] = (np.sin(2 * np.pi * fc2 * k) -
                np.sin(2 * np.pi * fc1 * k)) / (np.pi * k)

w = 0.54 - 0.46 * np.cos(2 * np.pi * n / (N - 1))
h_manual = h * w

# Built-in implementation
h_builtin = firwin(
    N,
    [fc1, fc2],
    pass_zero=False,
    window='hamming'
)

# Frequency response
freq1, H1 = freqz(h_manual, worN=4096)
freq2, H2 = freqz(h_builtin, worN=4096)

db1 = 20 * np.log10(np.maximum(np.abs(H1), 1e-10))
db2 = 20 * np.log10(np.maximum(np.abs(H2), 1e-10))

# Impulse response
plt.figure(figsize=(10, 4))

plt.stem(h_manual, linefmt='b-', markerfmt='bo',
         basefmt=' ', label='Manual')

plt.stem(h_builtin, linefmt='r--', markerfmt='rx',
         basefmt=' ', label='Built-in')

plt.title("Impulse Response")
plt.xlabel("n")
plt.ylabel("Amplitude")
plt.grid(True)
plt.legend()

# Magnitude response
plt.figure(figsize=(10, 5))

plt.plot(freq1 / np.pi, db1, linewidth=2, label="Manual")
plt.plot(freq2 / np.pi, db2, '--', linewidth=2, label="Built-in")

plt.axvline(ws1, color='red', linestyle='--')
plt.axvline(wp1, color='green', linestyle='--')
plt.axvline(ws2, color='red', linestyle='--')
plt.axvline(wp2, color='green', linestyle='--')
plt.axhline(-50, color='black', linestyle=':')

plt.xlim(0, 1)
plt.ylim(-80, 5)

plt.grid(True)
plt.xlabel("Normalized Frequency (×π rad/sample)")
plt.ylabel("Magnitude (dB)")
plt.title("Magnitude Response")
plt.legend()

plt.show()