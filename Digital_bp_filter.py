import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import buttord, butter, freqz



# Filter Specifications
wp = [0.35, 0.65]      # Passband edges (normalized)
ws = [0.20, 0.80]      # Stopband edges (normalized)
Rp = 1                 # Passband ripple (dB)
As = 60                # Stopband attenuation (dB)



N, Wn = buttord(wp, ws, Rp, As)

print("\n")
print("BUTTERWORTH BANDPASS FILTER DESIGN")
print("\n")
print(f"Minimum Filter Order (N): {N}")
print(f"Critical Frequencies (Wn): {Wn}")



b, a = butter(N, Wn, btype='bandpass')

print("\nNumerator Coefficients (b):")
print(np.round(b, 8))

print("\nDenominator Coefficients (a):")
print(np.round(a, 8))



w, h = freqz(b, a, worN=4096)

frequency = w / np.pi
magnitude = 20 * np.log10(np.maximum(np.abs(h), 1e-10))



passband = (frequency >= 0.35) & (frequency <= 0.65)
stopband1 = frequency <= 0.20
stopband2 = frequency >= 0.80

passband_mag = magnitude[passband]
stopband_mag = np.concatenate((magnitude[stopband1], magnitude[stopband2]))

passband_ripple = np.max(passband_mag) - np.min(passband_mag)
stopband_attenuation = -np.max(stopband_mag)

print("\n")
print("SPECIFICATION VERIFICATION")
print("\n")
print(f"Passband Ripple       : {passband_ripple:.3f} dB")
print(f"Stopband Attenuation  : {stopband_attenuation:.3f} dB")

if passband_ripple <= Rp:
    print("✓ Passband ripple specification satisfied.")
else:
    print("✗ Passband ripple specification NOT satisfied.")

if stopband_attenuation >= As:
    print("✓ Stopband attenuation specification satisfied.")
else:
    print("✗ Stopband attenuation specification NOT satisfied.")



plt.figure(figsize=(10, 5))

plt.plot(frequency, magnitude,
         linewidth=2,
         label="Magnitude Response")

# Specification lines
plt.axvline(0.20, color='red', linestyle='--', label='Stopband Edge')
plt.axvline(0.35, color='green', linestyle='--', label='Passband Edge')
plt.axvline(0.65, color='green', linestyle='--')
plt.axvline(0.80, color='red', linestyle='--')

plt.axhline(-1, color='black', linestyle=':', label='1 dB Ripple')
plt.axhline(-60, color='purple', linestyle=':', label='60 dB Attenuation')

plt.xlim(0, 1)
plt.ylim(-80, 5)

plt.grid(True)
plt.xlabel("Normalized Frequency (×π rad/sample)")
plt.ylabel("Magnitude (dB)")
plt.title("Butterworth Bandpass Filter")
plt.legend(loc="best")

plt.tight_layout()
plt.show()