import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import cheb1ord, cheby1, freqz

# Specifications
wp = 0.20
ws = 0.30
Rp = 1
As = 16

# Minimum filter order
N, Wn = cheb1ord(wp, ws, Rp, As)

print("\n")
print("CHEBYSHEV TYPE-I LOWPASS FILTER")
print("\n")
print(f"Minimum Filter Order (N): {N}")
print(f"Cutoff Frequency (Wn): {Wn:.4f}")

# Design filter
b, a = cheby1(N, Rp, Wn, btype='low')

print("\nNumerator Coefficients (b):")
print(np.round(b, 6))

print("\nDenominator Coefficients (a):")
print(np.round(a, 6))

# Frequency response
w, h = freqz(b, a, worN=4096)

frequency = w / np.pi
magnitude = 20 * np.log10(np.maximum(np.abs(h), 1e-10))

# Verify specifications
passband = frequency <= wp
stopband = frequency >= ws

passband_mag = magnitude[passband]
stopband_mag = magnitude[stopband]

passband_ripple = np.max(passband_mag) - np.min(passband_mag)
stopband_attenuation = -np.max(stopband_mag)

print("\n")
print("SPECIFICATION VERIFICATION")
print("\n")
print(f"Passband Ripple      : {passband_ripple:.3f} dB")
print(f"Stopband Attenuation : {stopband_attenuation:.3f} dB")

if passband_ripple <= Rp:
    print("✓ Passband ripple specification satisfied.")
else:
    print("✗ Passband ripple specification NOT satisfied.")

if stopband_attenuation >= As:
    print("✓ Stopband attenuation specification satisfied.")
else:
    print("✗ Stopband attenuation specification NOT satisfied.")

# Plot magnitude response
plt.figure(figsize=(10, 5))
plt.plot(frequency, magnitude, linewidth=2)

plt.axvline(wp, color='green', linestyle='--', label='Passband Edge')
plt.axvline(ws, color='red', linestyle='--', label='Stopband Edge')

plt.axhline(-Rp, color='black', linestyle=':', label='1 dB Ripple')
plt.axhline(-As, color='purple', linestyle=':', label='16 dB Attenuation')

plt.xlim(0, 1)
plt.ylim(-40, 5)

plt.grid(True)
plt.xlabel("Normalized Frequency (×π rad/sample)")
plt.ylabel("Magnitude (dB)")
plt.title("Chebyshev Type-I Lowpass Filter")
plt.legend()

plt.tight_layout()
plt.show()